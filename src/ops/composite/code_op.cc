#include "core/grad.h"
// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <algorithm>
#include <cmath>
#include "core/var.h"
#include "ops/composite/code_op.h"
#include "runtime/rng_state.h"
#include "ops/composite/code_source.h"
#include "ops/op_register.h"
#include "runtime/device.h"
#include "runtime/backend.h"
#include "runtime/graph_capture.h"
#include "runtime/jit_policy.h"
#include <mutex>
#include <sstream>
#include <cstring>
#include <unordered_map>

#define __inline_static__ inline static

#ifndef JIT

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);
DECLARE_FLAG(int, amp_reg);
DECLARE_FLAG(int, keep_graph);
bool state_capture_active();

static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
static auto make_contiguous = op_constructor<VarPtr, Var*>("contiguous");
static auto make_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
static auto make_ternary = op_constructor<VarPtr, Var*, Var*, Var*>("ternary");
static auto make_number = op_constructor<VarPtr, float, Var*>("number");

JT_DEFINE_NODE_POOL(CodeOp)

int current_code_math_policy_tag() {
    const string& m = runtime_flag_cuda_kernel_math();
    if (m == "strict") return 1;
    if (m == "fast") return 2;
    return 0;
}

bool CodeOp::has_custom_loop_options() const {
    for (Var* out : _outputs) {
        if (out->loop_options) return true;
    }
    return false;
}

bool CodeOp::cached_entry_matches(BackendId actual_backend) {
    if (debug_mode) return false;
    if (!cached_jit_entry) return false;
    if (cached_entry_backend != static_cast<int>(actual_backend)) return false;
    if (cached_entry_use_int64 != (uses_int64_index() ? 1 : 0)) return false;
    if (actual_backend != BackendId::Cpu
            && cached_entry_math_tag != current_code_math_policy_tag())
        return false;
    if (has_custom_loop_options()) return false;
    return true;
}

static auto make_code_prepared = op_constructor<
    VarPtr, NanoVector, NanoString, vector<Var*>&&,
    const string*, const string*, CodeScalars&&, DataMap&&, string&&,
    std::shared_ptr<CodeEntrySlot>, vector<string>&&, string&&, vector<string>&&, string&&,
    std::shared_ptr<CodeGradCache>, std::shared_ptr<const DataMap>>("code");

static auto make_code_prepared_multi = op_constructor<
    vector<VarPtr>, vector<NanoVector>&&, vector<NanoString>&&, vector<Var*>&&,
    const string*, const string*, CodeScalars&&, DataMap&&, string&&,
    std::shared_ptr<CodeEntrySlot>, vector<string>&&, string&&, vector<string>&&, string&&,
    std::shared_ptr<CodeGradCache>, std::shared_ptr<const DataMap>>("code");
    
static inline void check_vary_shape(NanoVector v) {
    USER_CHECK(v.size()) << "Vary shape should not be zero dimension";
    for (int i=0; i<v.size(); i++)
        USER_CHECK((i == 0) ^ (v[i] >= 0))
            << "Vary shape should only occur in the first dimension:" << v;
}

CodeOp::CodeOp(NanoVector shape, NanoString dtype, vector<Var*>&& inputs, 
    string&& cpu_src, vector<string>&& cpu_grad_src, string&& cpu_header, 
    string&& cuda_src, vector<string>&& cuda_grad_src, string&& cuda_header,
    DataMap&& data, string&& backend)
    : _inputs(inputs), cpu_src(move(cpu_src)), cpu_grad_src(move(cpu_grad_src)), cpu_header(move(cpu_header)),
    cuda_src(move(cuda_src)), cuda_grad_src(move(cuda_grad_src)), cuda_header(move(cuda_header)), 
    data(move(data)), backend(move(backend))
{
    set_flag(OpFlags::_cpu, !!this->cpu_src.size());
    set_flag(OpFlags::_cuda, !!this->cuda_src.size());
    _outputs.push_back(create_output(shape, dtype));

    if (_outputs[0]->num < 0) {
        check_vary_shape(_outputs[0]->shape);
    }
    configure_grad();
}

CodeOp::CodeOp(NanoVector shape, NanoString dtype, vector<Var*>&& inputs,
               const string* cuda_token, DataMap&& data, string&& backend)
    : CodeOp(move(shape), dtype, move(inputs), "", {}, "", "", {}, "", move(data), move(backend)) {
    CHECK(cuda_token && is_code_source_token(*cuda_token))
        << "prepared device code requires an interned source token";
    prepared_cuda_source = cuda_token;
    set_flag(OpFlags::_cuda);
}

CodeOp::CodeOp(NanoVector shape, NanoString dtype, vector<Var*>&& inputs,
               const string* cpu_token, const string* cuda_token,
               CodeScalars&& scalar_args_in, DataMap&& data_in, string&& backend_in,
               std::shared_ptr<CodeEntrySlot> cache_slot,
               vector<string>&& cpu_grad_in, string&& cpu_header_in,
               vector<string>&& cuda_grad_in, string&& cuda_header_in,
               std::shared_ptr<CodeGradCache> grad_cache_in,
               std::shared_ptr<const DataMap> shared_data_in)
    : _inputs(inputs),
      cpu_grad_src(move(cpu_grad_in)), cpu_header(move(cpu_header_in)),
      cuda_grad_src(move(cuda_grad_in)), cuda_header(move(cuda_header_in)),
      data(move(data_in)), shared_data(move(shared_data_in)),
      scalar_args(move(scalar_args_in)), backend(move(backend_in)),
      prepared_cpu_source(cpu_token), prepared_cuda_source(cuda_token),
      entry_cache_slot(move(cache_slot)), grad_cache(move(grad_cache_in)) {
    if (cpu_token) {
        CHECK(is_code_source_token(*cpu_token))
            << "prepared cpu code requires an interned source token";
        set_flag(OpFlags::_cpu, 1);
    } else {
        set_flag(OpFlags::_cpu, 0);
    }
    if (cuda_token) {
        CHECK(is_code_source_token(*cuda_token))
            << "prepared device code requires an interned source token";
        set_flag(OpFlags::_cuda, 1);
    } else {
        set_flag(OpFlags::_cuda, 0);
    }
    if (entry_cache_slot) {
        entry_cache_slot->try_load(
            cached_jit_entry, nvrtc_code_kernel,
            cached_entry_backend, cached_entry_use_int64, cached_entry_math_tag);
    }
    _outputs.push_back(create_output(shape, dtype));
    if (_outputs[0]->num < 0) {
        check_vary_shape(_outputs[0]->shape);
    }
    configure_grad();
}


CodeOp::CodeOp(NanoVector shape, NanoString dtype, vector<Var*>&& inputs,
               const string* cuda_token, DataMap&& data, string&& backend, bool strided_inputs)
    : CodeOp(move(shape), dtype, move(inputs), cuda_token, move(data), move(backend)) {
    CHECK(strided_inputs) << "prepared CUDA source must explicitly accept strided inputs";
}

CodeOp::CodeOp(
    vector<NanoVector>&& shapes, vector<NanoString>&& dtypes, vector<Var*>&& inputs, 
    string&& cpu_src, vector<string>&& cpu_grad_src, string&& cpu_header, 
    string&& cuda_src, vector<string>&& cuda_grad_src, string&& cuda_header,
    DataMap&& data, string&& backend)
    : _inputs(inputs), cpu_src(move(cpu_src)), cpu_grad_src(move(cpu_grad_src)), cpu_header(move(cpu_header)),
    cuda_src(move(cuda_src)), cuda_grad_src(move(cuda_grad_src)), cuda_header(move(cuda_header)), 
    data(move(data)), backend(move(backend))
{
    set_flag(OpFlags::_cpu, !!this->cpu_src.size());
    set_flag(OpFlags::_cuda, !!this->cuda_src.size());
    init_multi_outputs(shapes, dtypes);
    configure_grad();
}

CodeOp::CodeOp(vector<NanoVector>&& shapes, vector<NanoString>&& dtypes,
               vector<Var*>&& inputs, const string* cuda_token, DataMap&& data, string&& backend)
    : CodeOp(move(shapes), move(dtypes), move(inputs), "", {}, "", "", {}, "",
             move(data), move(backend)) {
    CHECK(cuda_token && is_code_source_token(*cuda_token))
        << "prepared device code requires an interned source token";
    prepared_cuda_source = cuda_token;
    set_flag(OpFlags::_cuda);
}

CodeOp::CodeOp(vector<NanoVector>&& shapes, vector<NanoString>&& dtypes,
               vector<Var*>&& inputs, const string* cpu_token, const string* cuda_token,
               CodeScalars&& scalar_args_in, DataMap&& data_in, string&& backend_in,
               std::shared_ptr<CodeEntrySlot> cache_slot,
               vector<string>&& cpu_grad_in, string&& cpu_header_in,
               vector<string>&& cuda_grad_in, string&& cuda_header_in,
               std::shared_ptr<CodeGradCache> grad_cache_in,
               std::shared_ptr<const DataMap> shared_data_in)
    : _inputs(inputs),
      cpu_grad_src(move(cpu_grad_in)), cpu_header(move(cpu_header_in)),
      cuda_grad_src(move(cuda_grad_in)), cuda_header(move(cuda_header_in)),
      data(move(data_in)), shared_data(move(shared_data_in)),
      scalar_args(move(scalar_args_in)), backend(move(backend_in)),
      prepared_cpu_source(cpu_token), prepared_cuda_source(cuda_token),
      entry_cache_slot(move(cache_slot)), grad_cache(move(grad_cache_in)) {
    if (cpu_token) {
        CHECK(is_code_source_token(*cpu_token))
            << "prepared cpu code requires an interned source token";
        set_flag(OpFlags::_cpu, 1);
    } else {
        set_flag(OpFlags::_cpu, 0);
    }
    if (cuda_token) {
        CHECK(is_code_source_token(*cuda_token))
            << "prepared device code requires an interned source token";
        set_flag(OpFlags::_cuda, 1);
    } else {
        set_flag(OpFlags::_cuda, 0);
    }
    if (entry_cache_slot) {
        entry_cache_slot->try_load(
            cached_jit_entry, nvrtc_code_kernel,
            cached_entry_backend, cached_entry_use_int64, cached_entry_math_tag);
    }
    init_multi_outputs(shapes, dtypes);
    configure_grad();
}

void CodeOp::init_multi_outputs(const vector<NanoVector>& shapes, const vector<NanoString>& dtypes) {
    USER_CHECKop(shapes.size(),==,dtypes.size()) << "Number of outputs' shapes and dtypes should be the same";
    _outputs.resize(shapes.size());
    USER_CHECKop(_outputs.size(),>,0);
    for (int i=0; i<(int)shapes.size(); i++) {
        _outputs[i] = create_output(shapes[i], dtypes[i]);
        if (_outputs[i]->num < 0) {
            check_vary_shape(_outputs[i]->shape);
        }
    }
}

CodeOp::CodeOp(
    vector<Var*>&& inputs, vector<Var*>&& outputs, 
    string&& cpu_src, vector<string>&& cpu_grad_src, string&& cpu_header, 
    string&& cuda_src, vector<string>&& cuda_grad_src, string&& cuda_header,
    DataMap&& data, string&& backend)
    : _inputs(inputs), cpu_src(move(cpu_src)), cpu_grad_src(move(cpu_grad_src)), cpu_header(move(cpu_header)),
    cuda_src(move(cuda_src)), cuda_grad_src(move(cuda_grad_src)), cuda_header(move(cuda_header)), 
    data(move(data)), backend(move(backend))
{
    set_flag(OpFlags::_cpu, !!this->cpu_src.size());
    set_flag(OpFlags::_cuda, !!this->cuda_src.size());
    _outputs.resize(outputs.size());
    USER_CHECKop(_outputs.size(),>,0);
    for (int i=0; i<outputs.size(); i++) {
        auto o = outputs[i];
        _outputs[i] = create_output(o->shape, o->dtype());
        _outputs[i]->share_with(o);
        /*
            TODO: vary shape not allowed in direct output
        */
    }
    order_bound_outputs = this->data.erase("_order_prepared_storage_writes") != 0;
    configure_grad();
}

void CodeOp::infer_shape() {
    if (!order_bound_outputs) return;
    order_bound_outputs = false;
    vector<Var*> written;
    for (Var* output : _outputs)
        if (output->share_src) written.push_back(output->share_src);
    // Custom prepared kernels write these allocations directly. Existing
    // readers need an edge to the write while the graph is still lazy.
    order_after_readers(this, written);
}

static inline uint64 full_mask_for_count(size_t count) {
    return count >= 64 ? ~uint64(0) : ((uint64(1) << count) - 1);
}

static bool parse_multi_grad_masks(
    const DataMap& d, size_t n_in, size_t n_out,
    uint64& in_mask, uint64& out_mask
) {
    const uint64 all_in = full_mask_for_count(n_in);
    const uint64 all_out = full_mask_for_count(n_out);
    in_mask = all_in;
    out_mask = all_out;
    bool has_custom = false;
    auto it_in = d.find("multi_grad_read_inputs_mask");
    if (it_in != d.end()) {
        USER_CHECK(std::isfinite(it_in->second) && std::floor(it_in->second) == it_in->second
                   && it_in->second >= 0.0 && n_in <= 53)
            << "multi_grad_read_inputs_mask must be a non-negative integer bitmask";
        in_mask = static_cast<uint64>(it_in->second) & all_in;
        has_custom = true;
    }
    auto it_out = d.find("multi_grad_read_outputs_mask");
    if (it_out != d.end()) {
        USER_CHECK(std::isfinite(it_out->second) && std::floor(it_out->second) == it_out->second
                   && it_out->second >= 0.0 && n_out <= 53)
            << "multi_grad_read_outputs_mask must be a non-negative integer bitmask";
        out_mask = static_cast<uint64>(it_out->second) & all_out;
        has_custom = true;
    }
    return has_custom;
}

void CodeOp::configure_grad() {
    USER_CHECK(backend.empty() || backend == "cuda" || backend == "acl"
               || backend == "rocm" || backend == "corex")
        << "code backend must be cuda, acl, rocm, or corex";
    const bool has_grad = cuda_grad_src.size() || cpu_grad_src.size()
        || (grad_cache && grad_cache->has_grad());
    if (!has_grad)
        set_flag(OpFlags::_manual_set_vnbb);
    const DataMap& d = effective_data();
    auto it_dbg = d.find("_jt_code_debug");
    debug_mode = (it_dbg != d.end() && it_dbg->second != 0.0);
    if (debug_mode) {
        // Never reuse or publish into a shared non-debug CodeEntrySlot.
        entry_cache_slot.reset();
        cached_jit_entry = nullptr;
        nvrtc_code_kernel = nullptr;
        cached_entry_backend = -1;
        cached_entry_use_int64 = -1;
        cached_entry_math_tag = -1;
    }
    if (d.count("uses_rng")
            || (!cuda_src.empty()
                && (cuda_src.find("DropoutOpRunner") != string::npos
                    || cuda_src.find("MultinomialOpRunner") != string::npos
                    || cuda_src.find("reserve_acl_random") != string::npos
                    || cuda_src.find("curand") != string::npos))
            || (!cpu_src.empty()
                && cpu_src.find("host_engine") != string::npos)) {
        note_rng_op_enqueued();
    }
    auto iter = d.find("multi_grad");
    if (iter != d.end() && iter->second != 0) {
        USER_CHECK(has_grad)
            << "multi-output code gradient requires a gradient source";
        set_flag(OpFlags::_grads);
        uint64 in_mask = 0, out_mask = 0;
        if (parse_multi_grad_masks(d, _inputs.size(), _outputs.size(), in_mask, out_mask)) {
            set_flag(OpFlags::_manual_set_vnbb);
            bool any_grad_input = false;
            for (Var* v : _inputs) {
                if (!v->is_stop_grad()) { any_grad_input = true; break; }
            }
            if (!runtime_flag_no_grad() && any_grad_input) {
                for (size_t i = 0; i < _inputs.size(); ++i)
                    if ((in_mask >> i) & 1ull)
                        _inputs[i]->set_flag(VarFlags::_needed_by_backward);
                for (size_t i = 0; i < _outputs.size(); ++i)
                    if ((out_mask >> i) & 1ull)
                        _outputs[i]->set_flag(VarFlags::_needed_by_backward);
            }
        }
    }
}


// Marks an op built by CodeOp::grad(s): its source is a user's gradient, and
// nothing says how to differentiate that again.
static const char* code_backward_key = "code_backward";

static void reject_second_derivative(const DataMap& data) {
    USER_CHECK(!data.count(code_backward_key))
        << "jt.code: cannot differentiate a jt.code gradient again. Its "
           "backward is the cpu_grad_src/cuda_grad_src source, and no rule "
           "says how that source changes with its inputs, so a second "
           "derivative through it (a Hessian, a gradient penalty, "
           "jacfwd(grad(f))) used to come back as 0. Write the op as a "
           "jt.Function whose grad() uses differentiable jittor ops to "
           "differentiate it twice.";
}

static uint64 compute_grad_slot_key(
    bool is_multi_grad, int v_index, int out_index, int btag, int mtag, int i64tag,
    const vector<Var*>& inputs,
    const NanoVector* out_shapes, const NanoString* out_dtypes, size_t n_out,
    int aux_out_index = -1,
    const string* cpu_tok = nullptr, const string* cuda_tok = nullptr,
    uint64 in_mask = ~uint64(0), uint64 out_mask = ~uint64(0),
    size_t orig_n_in = 0, size_t orig_n_out = 0
) {
    uint64 h = 14695981039346656037ull;
    auto mix = [&](uint64 v) { h ^= v; h *= 1099511628211ull; };
    mix(is_multi_grad ? 1ull : 0ull);
    mix(static_cast<uint64>(v_index + 1));
    mix(static_cast<uint64>(out_index + 1));
    mix(static_cast<uint64>(aux_out_index + 2));
    mix(static_cast<uint64>(reinterpret_cast<uintptr_t>(cpu_tok)));
    mix(static_cast<uint64>(reinterpret_cast<uintptr_t>(cuda_tok)));
    mix(in_mask);
    mix(out_mask);
    mix(static_cast<uint64>(orig_n_in));
    mix(static_cast<uint64>(orig_n_out));
    mix(static_cast<uint64>(btag));
    mix(static_cast<uint64>(mtag));
    mix(static_cast<uint64>(i64tag));
    mix(static_cast<uint64>(inputs.size()));
    mix(static_cast<uint64>(n_out));
    for (Var* v : inputs) {
        mix(static_cast<uint64>(v->dtype().data));
        mix(static_cast<uint64>(v->shape.size()));
    }
    for (size_t i = 0; i < n_out; ++i) {
        mix(static_cast<uint64>(out_dtypes[i].data));
        mix(static_cast<uint64>(out_shapes[i].size()));
    }
    return h;
}

static string build_grad_alias_block(
    int n_in, int n_out, int out_index, uint64 in_mask, uint64 out_mask,
    int aux_out_index = -1
) {
    const uint64 all_in = full_mask_for_count(n_in);
    std::stringstream new_alias;
    int kept_in = 0;
    for (int i = 0; i < n_in; ++i) {
        if (!((in_mask >> i) & 1ull)) continue;
        if (in_mask != all_in) {
            new_alias << "\n@alias(pin" << JK::dec3(i) << ",in" << JK::dec3(kept_in) << ")\n";
        }
        ++kept_in;
    }
    new_alias << "\n@alias(dout,in" << JK::dec3(kept_in) << ")\n";
    int next_slot = kept_in + 1;
    if (aux_out_index >= 0) {
        new_alias << "\n@alias(dout_aux,in" << JK::dec3(next_slot) << ")\n";
        ++next_slot;
    }
    for (int i = 0; i < n_out; ++i) {
        if (!((out_mask >> i) & 1ull)) continue;
        new_alias << "\n@alias(pout" << JK::dec3(i) << ",in" << JK::dec3(next_slot) << ")\n";
        if (i == out_index)
            new_alias << "\n@alias(pout,in" << JK::dec3(next_slot) << ")\n";
        ++next_slot;
    }
    return new_alias.str();
}

static bool lookup_or_build_grad_tokens(
    CodeGradCache& cache, int v_index, int n_in, int n_out, int out_index,
    const string*& out_cpu_tok, const string*& out_cuda_tok,
    uint64 in_mask = ~uint64(0), uint64 out_mask = ~uint64(0),
    int aux_out_index = -1
) {
    in_mask &= full_mask_for_count(n_in);
    out_mask &= full_mask_for_count(n_out);
    {
        std::lock_guard<std::mutex> lock(cache.mu);
        for (const auto& e : cache.token_entries) {
            if (e.v_index == v_index && e.n_in == n_in
                    && e.n_out == n_out && e.out_index == out_index
                    && e.aux_out_index == aux_out_index
                    && e.in_mask == in_mask && e.out_mask == out_mask) {
                out_cpu_tok = e.cpu_tok;
                out_cuda_tok = e.cuda_tok;
                return out_cpu_tok != nullptr || out_cuda_tok != nullptr;
            }
        }
    }
    const string& cpu_gsrc = v_index < (int)cache.cpu_grad_src.size() ? cache.cpu_grad_src[v_index] : "";
    const string& cuda_gsrc = v_index < (int)cache.cuda_grad_src.size() ? cache.cuda_grad_src[v_index] : "";
    if (!cpu_gsrc.size() && !cuda_gsrc.size()) {
        out_cpu_tok = nullptr;
        out_cuda_tok = nullptr;
        return false;
    }
    auto alias = build_grad_alias_block(n_in, n_out, out_index, in_mask, out_mask, aux_out_index);
    const string* cpu_tok = cpu_gsrc.size() ? &code_source_token(alias + cache.cpu_header, cpu_gsrc) : nullptr;
    const string* cuda_tok = cuda_gsrc.size() ? &code_source_token(alias + cache.cuda_header, cuda_gsrc) : nullptr;
    {
        std::lock_guard<std::mutex> lock(cache.mu);
        bool exists = false;
        for (const auto& entry : cache.token_entries) {
            if (entry.v_index == v_index && entry.n_in == n_in
                    && entry.n_out == n_out && entry.out_index == out_index
                    && entry.aux_out_index == aux_out_index
                    && entry.in_mask == in_mask && entry.out_mask == out_mask) {
                exists = true;
                break;
            }
        }
        if (!exists && cache.token_entries.size() < 16) {
            cache.token_entries.push_back({v_index, n_in, n_out, out_index, aux_out_index, in_mask, out_mask, cpu_tok, cuda_tok});
        }
    }
    out_cpu_tok = cpu_tok;
    out_cuda_tok = cuda_tok;
    return true;
}

VarPtr CodeOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    const DataMap& d = effective_data();
    if (d.count(code_backward_key) && d.count("higher_order_zero")) {
        // The generated backward is zero with respect to the original input,
        // but linear in its incoming dout. Preserve auxiliary dout edges for
        // mixed derivatives through trainable upstream multipliers.
        auto it_dout = d.find("code_backward_dout_index");
        const int dout_index = it_dout == d.end() ? -1 : int(it_dout->second);
        if (v_index == dout_index && dout->shape == v->shape) return dout;
        if (v_index != 0) return make_number(0, v).ptr;
        auto never = make_binary(v, v, ns_less);
        return make_ternary(never.ptr, v, make_number(0, v).ptr);
    }
    reject_second_derivative(d);
    int out_index = -1;
    for (int i = 0; i < (int)_outputs.size(); ++i) {
        if (_outputs[i] == out) { out_index = i; break; }
    }
    const string* cpu_tok = nullptr;
    const string* cuda_tok = nullptr;
    if (grad_cache) {
        if (!lookup_or_build_grad_tokens(*grad_cache, v_index, (int)_inputs.size(),
                                         (int)_outputs.size(), out_index, cpu_tok, cuda_tok))
            return nullptr;
    } else {
        const string& cpu_gsrc = v_index < (int)cpu_grad_src.size() ? cpu_grad_src[v_index] : "";
        const string& cuda_gsrc = v_index < (int)cuda_grad_src.size() ? cuda_grad_src[v_index] : "";
        if (!cuda_gsrc.size() && !cpu_gsrc.size()) return nullptr;
        std::stringstream new_alias;
        new_alias << "\n@alias(dout,in" << JK::dec3(_inputs.size()) << ")\n";
        for (int i=0; i<(int)_outputs.size(); i++) {
            int idx = (int)_inputs.size() + 1 + i;
            new_alias << "\n@alias(pout" << JK::dec3(i) << ",in" << JK::dec3(idx) << ")\n";
            if (_outputs[i] == out)
                new_alias << "\n@alias(pout,in" << JK::dec3(idx) << ")\n";
        }
        auto alias = new_alias.str();
        cpu_tok = cpu_gsrc.size() ? &code_source_token(alias + cpu_header, cpu_gsrc) : nullptr;
        cuda_tok = cuda_gsrc.size() ? &code_source_token(alias + cuda_header, cuda_gsrc) : nullptr;
    }
    vector<Var*> inputs;
    inputs.reserve(_inputs.size() + 1 + _outputs.size());
    inputs.insert(inputs.end(), _inputs.begin(), _inputs.end());
    inputs.push_back(dout);
    for (int i=0; i<(int)_outputs.size(); i++)
        inputs.push_back(_outputs[i]);

    DataMap gradient_data;
    std::shared_ptr<const DataMap> grad_shared_data;
    if (!debug_mode && backend == "acl" && grad_cache && data.empty()
            && shared_data == grad_cache->forward_default_data
            && grad_cache->single_grad_data) {
        grad_shared_data = grad_cache->single_grad_data;
    } else {
        gradient_data = d;
        gradient_data[code_backward_key] = 1;
        gradient_data["code_backward_dout_index"] = double(_inputs.size());
    }
    CodeScalars grad_scalars = scalar_args;
    std::shared_ptr<CodeEntrySlot> slot;
    if (grad_cache && !debug_mode) {
        const BackendId target_backend = execution_target_backend();
        const int btag = (target_backend != BackendId::Cpu && cuda_tok)
            ? static_cast<int>(target_backend) : static_cast<int>(BackendId::Cpu);
        const int mtag = (btag != static_cast<int>(BackendId::Cpu))
            ? current_code_math_policy_tag() : 0;
        const int i64tag = uses_int64_index() ? 1 : 0;
        const NanoVector& oshape = _inputs[v_index]->shape;
        const NanoString odtype = _inputs[v_index]->dtype();
        uint64 key = compute_grad_slot_key(
            false, v_index, out_index, btag, mtag, i64tag, inputs, &oshape, &odtype, 1,
            -1, cpu_tok, cuda_tok, full_mask_for_count(_inputs.size()),
            full_mask_for_count(_outputs.size()), _inputs.size(), _outputs.size());
        slot = grad_cache->get_or_create_slot(key);
    }
    VarPtr res = make_code_prepared(
        _inputs[v_index]->shape,
        _inputs[v_index]->dtype(),
        move(inputs),
        cpu_tok, cuda_tok,
        move(grad_scalars),
        move(gradient_data),
        string(backend),
        move(slot), {}, "", {}, "", nullptr, move(grad_shared_data)
    );
    if (res.ptr && res.ptr->input()) {
        static_cast<CodeOp*>(res.ptr->input())->is_code_backward = true;
    }
    return res;
}

void CodeOp::grads(Var** douts, VarPtr* dins) {
    const DataMap& d = effective_data();
    reject_second_derivative(d);
    if (grad_cache) {
        if (!grad_cache->has_grad()) return;
    } else {
        const string& cpu_gsrc = cpu_grad_src.size() ? cpu_grad_src[0] : "";
        const string& cuda_gsrc = cuda_grad_src.size() ? cuda_grad_src[0] : "";
        if (!cpu_gsrc.size() && !cuda_gsrc.size())
            return;
    }

    int output_index = 0;
    auto iter = d.find("multi_grad_output");
    if (iter != d.end()) {
        USER_CHECK(std::isfinite(iter->second) && std::floor(iter->second) == iter->second
                   && iter->second >= 0 && iter->second < _outputs.size())
            << "multi_grad_output must be a valid integer output index";
        output_index = int(iter->second);
    }
    USER_CHECKop(output_index,>=,0);
    USER_CHECKop(output_index,<,_outputs.size());

    int aux_out_index = -1;
    auto it_aux = d.find("multi_grad_aux_output");
    if (it_aux != d.end()) {
        USER_CHECK(std::isfinite(it_aux->second) && std::floor(it_aux->second) == it_aux->second
                   && it_aux->second >= 0 && it_aux->second < _outputs.size()
                   && int(it_aux->second) != output_index)
            << "multi_grad_aux_output must be a valid distinct integer output index";
        aux_out_index = int(it_aux->second);
    }

    int input_count = _inputs.size();
    iter = d.find("multi_grad_input_count");
    if (iter != d.end()) {
        USER_CHECK(std::isfinite(iter->second) && std::floor(iter->second) == iter->second
                   && iter->second > 0 && iter->second <= _inputs.size())
            << "multi_grad_input_count must be an integer within the input list";
        input_count = int(iter->second);
    }
    USER_CHECKop(input_count,>,0);
    USER_CHECKop(input_count,<=,_inputs.size());

    Var* dy = douts[output_index];
    Var* ds = (aux_out_index >= 0) ? douts[aux_out_index] : nullptr;
    if (dy == nullptr) {
        if (ds == nullptr) return;
        auto it_pt = d.find("multi_grad_aux_only_passthrough_mask");
        if (it_pt == d.end()) return;
        USER_CHECK(std::isfinite(it_pt->second) && std::floor(it_pt->second) == it_pt->second
                   && it_pt->second >= 0.0 && it_pt->second <= static_cast<double>(uint64(1) << 53)
                   && input_count <= 53)
            << "multi_grad_aux_only_passthrough_mask must be a non-negative integer bitmask";
        const uint64 pt_mask = static_cast<uint64>(it_pt->second);
        VarPtr shared_same_dtype;
        NanoString shared_dtype;
        for (int i = 0; i < input_count; ++i) {
            if (!((pt_mask >> i) & 1ull)) continue;
            const NanoString target_dt = _inputs[i]->dtype();
            if (ds->dtype() == target_dt) {
                dins[i] = VarPtr(ds);
            } else if (shared_same_dtype && shared_dtype == target_dt) {
                dins[i] = VarPtr(shared_same_dtype.ptr);
            } else {
                VarPtr casted = make_unary(ds, target_dt);
                if (!shared_same_dtype) {
                    shared_same_dtype = VarPtr(casted.ptr);
                    shared_dtype = target_dt;
                }
                dins[i] = move(casted);
            }
        }
        return;
    }

    const bool has_aux = (ds != nullptr);
    const int gsrc_index = has_aux ? 1 : 0;
    const int active_aux = has_aux ? aux_out_index : -1;

    bool share_out0_to_in1 = false;
    auto it_share = d.find("multi_grad_share_out0_to_in1");
    if (it_share != d.end() && it_share->second != 0) {
        USER_CHECK(input_count >= 2
                   && _inputs[0]->shape == _inputs[1]->shape
                   && _inputs[0]->dtype() == _inputs[1]->dtype())
            << "multi_grad_share_out0_to_in1 requires matching inputs[0] and inputs[1]";
        share_out0_to_in1 = true;
    }
    bool normalize_douts = false;
    auto it_norm = d.find("multi_grad_normalize_douts");
    if (it_norm != d.end() && it_norm->second != 0) {
        normalize_douts = true;
    }

    uint64 in_mask = 0, out_mask = 0;
    parse_multi_grad_masks(d, _inputs.size(), _outputs.size(), in_mask, out_mask);

    const string* cpu_tok = nullptr;
    const string* cuda_tok = nullptr;
    bool has_grad_tok = false;
    if (grad_cache) {
        has_grad_tok = lookup_or_build_grad_tokens(
            *grad_cache, gsrc_index, (int)_inputs.size(),
            (int)_outputs.size(), output_index, cpu_tok, cuda_tok,
            in_mask, out_mask, active_aux);
    } else {
        const string& cpu_gsrc = gsrc_index < (int)cpu_grad_src.size() ? cpu_grad_src[gsrc_index] : "";
        const string& cuda_gsrc = gsrc_index < (int)cuda_grad_src.size() ? cuda_grad_src[gsrc_index] : "";
        if (cpu_gsrc.size() || cuda_gsrc.size()) {
            auto alias = build_grad_alias_block(
                (int)_inputs.size(), (int)_outputs.size(), output_index, in_mask, out_mask, active_aux);
            cpu_tok = cpu_gsrc.size() ? &code_source_token(alias + cpu_header, cpu_gsrc) : nullptr;
            cuda_tok = cuda_gsrc.size() ? &code_source_token(alias + cuda_header, cuda_gsrc) : nullptr;
            has_grad_tok = (cpu_tok != nullptr || cuda_tok != nullptr);
        }
    }
    if (!has_grad_tok) {
        USER_CHECK(!has_aux)
            << "multi_grad_aux_output requires a second grad_src entry for combined backward";
        return;
    }

    Var* inplace_pout0 = nullptr;
    auto it_inplace = d.find("multi_grad_inplace_out0_from_pout");
    if (it_inplace != d.end() && input_count >= 1) {
        int p_idx = static_cast<int>(it_inplace->second);
        if (p_idx >= 0 && p_idx < static_cast<int>(_outputs.size())
                && p_idx != active_aux
                && ((out_mask >> p_idx) & 1ull)) {
            Var* p = _outputs[p_idx];
            if (!current_grad_retain_graph() && p && !p->holder && p->_outputs.empty()
                    && !p->capture_owners && !p->flag(VarFlags::_kept)
                    && !p->share_src && !p->share_prev && !p->share_next
                    && p->shape == _inputs[0]->shape
                    && p->dtype() == _inputs[0]->dtype()
                    && p->is_contiguous()) {
                inplace_pout0 = p;
            }
        }
    }

    VarPtr dy_cast_holder, dy_contig_holder;
    VarPtr ds_cast_holder, ds_contig_holder;
    if (normalize_douts) {
        if (dy->dtype() != _outputs[output_index]->dtype()) {
            dy_cast_holder = make_unary(dy, _outputs[output_index]->dtype());
            dy = dy_cast_holder.ptr;
        }
        if (!dy->is_contiguous()) {
            dy_contig_holder = make_contiguous(dy);
            dy = dy_contig_holder.ptr;
        }
        if (has_aux) {
            if (ds->dtype() != _outputs[aux_out_index]->dtype()) {
                ds_cast_holder = make_unary(ds, _outputs[aux_out_index]->dtype());
                ds = ds_cast_holder.ptr;
            }
            if (!ds->is_contiguous()) {
                ds_contig_holder = make_contiguous(ds);
                ds = ds_contig_holder.ptr;
            }
        }
    }

    vector<Var*> inputs;
    inputs.reserve(_inputs.size() + (has_aux ? 2 : 1) + _outputs.size());
    for (size_t i = 0; i < _inputs.size(); ++i)
        if ((in_mask >> i) & 1ull) inputs.push_back(_inputs[i]);
    inputs.push_back(dy);
    if (has_aux) inputs.push_back(ds);
    for (size_t i = 0; i < _outputs.size(); ++i)
        if ((out_mask >> i) & 1ull) inputs.push_back(_outputs[i]);

    const int expected_outputs = share_out0_to_in1 ? (input_count - 1) : input_count;
    vector<NanoVector> shapes;
    vector<NanoString> dtypes;
    shapes.reserve(expected_outputs);
    dtypes.reserve(expected_outputs);
    for (int i = 0; i < input_count; i++) {
        if (share_out0_to_in1 && i == 1) continue;
        auto input = _inputs[i];
        shapes.push_back(input->shape);
        dtypes.push_back(input->dtype());
    }
    DataMap gradient_data;
    std::shared_ptr<const DataMap> grad_shared_data;
    if (!debug_mode && backend == "acl" && grad_cache && data.empty()
            && shared_data == grad_cache->forward_default_data
            && grad_cache->multi_grad_data) {
        grad_shared_data = grad_cache->multi_grad_data;
    } else {
        gradient_data = d;
        gradient_data.erase("multi_grad");
        gradient_data.erase("multi_grad_output");
        gradient_data.erase("multi_grad_aux_output");
        gradient_data.erase("multi_grad_aux_only_passthrough_mask");
        gradient_data.erase("multi_grad_share_out0_to_in1");
        gradient_data.erase("multi_grad_normalize_douts");
        gradient_data.erase("multi_grad_input_count");
        gradient_data.erase("multi_grad_read_inputs_mask");
        gradient_data.erase("multi_grad_read_outputs_mask");
        gradient_data.erase("multi_grad_inplace_out0_from_pout");
        gradient_data[code_backward_key] = 1;
    }
    CodeScalars grad_scalars = scalar_args;
    std::shared_ptr<CodeEntrySlot> slot;
    if (grad_cache && !debug_mode) {
        const BackendId target_backend = execution_target_backend();
        const int btag = (target_backend != BackendId::Cpu && cuda_tok)
            ? static_cast<int>(target_backend) : static_cast<int>(BackendId::Cpu);
        const int mtag = (btag != static_cast<int>(BackendId::Cpu))
            ? current_code_math_policy_tag() : 0;
        const int i64tag = uses_int64_index() ? 1 : 0;
        uint64 key = compute_grad_slot_key(
            true, gsrc_index, output_index, btag, mtag, i64tag, inputs,
            shapes.data(), dtypes.data(), shapes.size(), active_aux,
            cpu_tok, cuda_tok, in_mask, out_mask, _inputs.size(), _outputs.size());
        slot = grad_cache->get_or_create_slot(key);
    }
    auto outputs = make_code_prepared_multi(
        move(shapes), move(dtypes), move(inputs),
        cpu_tok, cuda_tok,
        move(grad_scalars),
        move(gradient_data),
        string(backend),
        move(slot), {}, "", {}, "", nullptr, move(grad_shared_data)
    );
    CHECKop(outputs.size(),==,expected_outputs);
    if (!outputs.empty() && outputs[0].ptr && outputs[0].ptr->input()) {
        static_cast<CodeOp*>(outputs[0].ptr->input())->is_code_backward = true;
    }
    if (inplace_pout0 && !outputs.empty() && outputs[0].ptr) {
        outputs[0].ptr->share_with(inplace_pout0);
    }
    if (share_out0_to_in1) {
        dins[0] = move(outputs[0]);
        dins[1] = VarPtr(dins[0].ptr);
        for (int i = 2; i < input_count; ++i)
            dins[i] = move(outputs[i - 1]);
    } else {
        for (int i = 0; i < (int)outputs.size(); i++)
            dins[i] = move(outputs[i]);
    }
}

// The part of the key after "«HEADER:" is a pure function of the header and the
// source: it walks the source once, character by character, to lift the CUDA
// kernel definitions into the header. That walk was re-run on EVERY call, and an
// inference kernel's source runs to well over a kilobyte -- a four-figure loop of
// single-character appends in front of a kernel that itself takes about a
// microsecond. The distinct sources are few (one per specialised kernel), so
// remember the result. References into an unordered_map stay valid across
// rehashes, and the lock only guards the map, not the walk's cost.
// The user's text is spliced into this file's template, so without a #line the
// compiler reports its errors at a line of code_op.cc. Lines are counted from
// the start of the string the user passed; the template text that follows each
// piece is named as generated, not left to inherit the user's numbering.
static string code_op_build_tail(const string& header, const string& src) {
    string tail;
    tail.reserve(header.size() + src.size() + 160);
    tail += "#line 1 \"jt.code header\"\n";
    tail += header;
    tail += "\nnamespace jittor {\n#line 1 \"jt.code source\"\n";
    size_t split = find_code_host_body_offset(src);
    tail.append(src, 0, split);
    size_t code_line = 1 + std::count(src.begin(), src.begin() + split, '\n');
    tail += "\n}\n#line 1 \"jt.code generated wrapper\"\n";
    tail += "«CODE:#line " + S(code_line) + " \"jt.code source\"\n";
    tail.append(src, split, string::npos);
    return tail;
}

namespace {
// The full digest names a source; it is computed once, the first time the
// source is seen. Every launch after that finds its entry by a sampled key --
// the two sizes and a few words spread over the text -- and confirms it with a
// full comparison, which costs a fraction of digesting the text again: a 7.5 KB
// cuBLASLt Linear source took ~1.3 us to digest on every launch, as much as the
// rest of the launch. Sources that differ only between the samples share a key
// and are told apart by the comparison, never mistaken for each other.
inline void source_digest(const string& text, uint64& a, uint64& b) {
    const unsigned char* p = (const unsigned char*)text.data();
    size_t n = text.size(), i = 0;
    uint64 l0 = a, l1 = b, l2 = a ^ 0x452821E638D01377ull, l3 = b ^ 0xBE5466CF34E90C6Cull;
    for (; i + 32 <= n; i += 32) {
        uint64 w0, w1, w2, w3;
        memcpy(&w0, p + i, 8);
        memcpy(&w1, p + i + 8, 8);
        memcpy(&w2, p + i + 16, 8);
        memcpy(&w3, p + i + 24, 8);
        l0 = (l0 ^ w0) * 0x9E3779B97F4A7C15ull; l0 ^= l0 >> 29;
        l1 = (l1 ^ w1) * 0xC2B2AE3D27D4EB4Full; l1 ^= l1 >> 31;
        l2 = (l2 ^ w2) * 0x165667B19E3779F9ull; l2 ^= l2 >> 27;
        l3 = (l3 ^ w3) * 0xD6E8FEB86659FD93ull; l3 ^= l3 >> 33;
    }
    for (; i + 8 <= n; i += 8) {
        uint64 w;
        memcpy(&w, p + i, 8);
        l0 = (l0 ^ w) * 0x9E3779B97F4A7C15ull; l0 ^= l0 >> 29;
    }
    for (; i < n; i++)
        l1 = (l1 ^ p[i]) * 0x100000001B3ull;
    a = (l0 ^ (l2 >> 7) ^ (l3 << 11)) * 0x9E3779B97F4A7C15ull;
    b = (l1 ^ (l3 >> 13) ^ (l2 << 5)) * 0xC2B2AE3D27D4EB4Full;
    a ^= a >> 32; b ^= b >> 29;
}

inline uint64 sampled_key(const string& header, const string& src) {
    uint64 key = header.size() * 0x9E3779B97F4A7C15ull ^ src.size();
    for (const string* text : {&header, &src}) {
        size_t n = text->size();
        if (n < 8) {
            for (unsigned char c : *text) key = (key ^ c) * 0x100000001B3ull;
            continue;
        }
        const char* p = text->data();
        for (int k = 0; k < 16; k++) {
            uint64 w;
            memcpy(&w, p + (n - 8) * k / 15, 8);
            key = (key ^ w) * 0xC2B2AE3D27D4EB4Full;
            key ^= key >> 31;
        }
    }
    return key;
}

struct InternedSource {
    string header, src, token, tail;
};

std::mutex interned_lock;
std::unordered_multimap<uint64, InternedSource*> by_sample;
unordered_map<string, InternedSource*> by_token;
} // namespace

const string& code_source_token(const string& header, const string& src) {
    // The intern table owns its entries for the life of the runtime. A
    // thread can reuse recent text matches without sampling or locking it.
    static thread_local const InternedSource* recent[16]{};
    static thread_local unsigned next = 0;
    for (auto* entry : recent)
        if (entry && entry->src == src && entry->header == header)
            return entry->token;
    auto remember = [&](const InternedSource* entry) -> const string& {
        recent[next] = entry;
        next = (next + 1) % 16;
        return entry->token;
    };
    uint64 sample = sampled_key(header, src);
    std::lock_guard<std::mutex> guard(interned_lock);
    auto range = by_sample.equal_range(sample);
    for (auto it = range.first; it != range.second; ++it)
        if (it->second->src == src && it->second->header == header)
            return remember(it->second);
    // First sight of this text: name it by its full digest and build its tail.
    uint64 a = 0x243F6A8885A308D3ull ^ header.size(), b = 0x13198A2E03707344ull ^ src.size();
    source_digest(header, a, b);
    a ^= 0x1; b += 0x1;
    source_digest(src, a, b);
    auto* entry = new InternedSource{header, src, "", code_op_build_tail(header, src)};
    std::stringstream token;
    token << code_source_prefix << std::hex << a << '_' << b << '_' << std::dec << entry->tail.size();
    entry->token = token.str();
    int dup = 0;
    while (by_token.count(entry->token)) entry->token = token.str() + "_" + std::to_string(++dup);
    by_sample.emplace(sample, entry);
    by_token.emplace(entry->token, entry);
    return remember(entry);
}

const string* code_source_tail(const string& token) {
    std::lock_guard<std::mutex> guard(interned_lock);
    auto found = by_token.find(token);
    return found == by_token.end() ? nullptr : &found->second->tail;
}

bool code_source_raw(const string& token, const string*& out_header, const string*& out_src) {
    std::lock_guard<std::mutex> guard(interned_lock);
    auto found = by_token.find(token);
    if (found == by_token.end()) return false;
    out_header = &found->second->header;
    out_src = &found->second->src;
    return true;
}

const string& rotate_half_code_token() {
    static const string header;
    static const string src = R"(
    __global__ __launch_bounds__(256) static void rotate_halves(const in0_type* input, out0_type* out,
            long long count, int h, int s, int width, longlong3 strides) {
        for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < count;
                i += (long long)gridDim.x * blockDim.x) {
            const int d = i % width;
            const long long row = i / width;
            const long long hs = static_cast<long long>(h) * s;
            const long long start = row / hs * strides.x
                + row / s % h * strides.y + row % s * strides.z;
            const int half = width / 2;
            out[i] = d < half ? out0_type(-float(input[start + d + half]))
                               : input[start + d - half];
        }
        return;
    }
    const int blocks = std::min<int64_t>((out0->num + 255) / 256, 65535);
    rotate_halves<<<blocks, 256>>>(in0_p, out0_p, out0->num, in0_shape1, in0_shape2,
        in0_shape3, make_longlong3(in0->storage_stride(0), in0->storage_stride(1),
                                   in0->storage_stride(2)));
    #ifdef IS_ROCM
    CHECK(hipGetLastError() == hipSuccess);
    #else
    CHECK(cudaGetLastError() == cudaSuccess);
    #endif
    )";
    static const string* const code = &code_source_token(header, src);
    return *code;
}

CodeOp::CodeOp(NanoVector shape, NanoString dtype, vector<Var*>&& inputs, NativeCudaCode native)
    : CodeOp(shape, dtype, move(inputs), "", {}, "", "", {}, "", {}, "cuda") {
    CHECK(native.launch && _outputs[0]->is_stop_grad() && accelerator_backend_id() == BackendId::Cuda)
        << "precompiled CUDA code requires CUDA inference";
    native_cuda_code = native;
    set_flag(OpFlags::_cuda);
}

bool CodeOp::try_fuse_linear_epilogue(bool planning_held) {
    if (debug_mode || !linear_epilogue_consumer.active) return false;
    const auto cons = linear_epilogue_consumer;
    if (!cons.fused_cuda_source || cons.capture || cons.rows < 16) return false;
    if (!runtime_flag_no_grad() || amp_reg || keep_graph != 0
            || graph_capture_active() || state_capture_active()
            || backend_deterministic_algorithms_enabled()
            || accelerator_backend_id() != BackendId::Cuda
            || requested_backend() != BackendId::Cuda
            || rematerialization_owner != 0)
        return false;
    if (Op::_inputs.size() != 1 || Op::_outputs.size() != 1
            || _inputs.size() != 1 || _outputs.size() != 1)
        return false;
    if (Op::_inputs[0].is_control() || Op::_outputs[0].index < 0)
        return false;
    Var* y = _inputs[0];
    Var* out = _outputs[0];
    if (!y || !out || Op::_inputs[0].node != y || Op::_outputs[0].node != out)
        return false;
    // Execution-planning exclusivity: do not retire `y` if any Python holder,
    // second graph consumer, storage alias, capture owner, or mutation observes it.
    if (y->is_finished() || y->holder || y->allocator || y->mem_ptr
            || y->is_sharing() || y->share_next || y->share_src
            || y->autograd_alias
            || y->flag(VarFlags::_kept)
            || y->flags.get(NodeFlags::_fetch)
            || y->flag(VarFlags::_needed_by_backward)
            || y->flag(VarFlags::_capture_dynamic_input)
            || y->flag(VarFlags::_execution_failed)
            || y->flag(VarFlags::_is_swapped)
            || y->flag(VarFlags::_host_resident)
            || y->capture_owners != 0 || y->grad_hook
            || !y->is_stop_grad() || !y->is_contiguous()
            || y->storage_offset_bytes != 0
            || y->has_dynamic_shape() || y->has_unresolved_storage_layout()
            || y->_outputs.size() != 1
            || y->_outputs.front().node != this
            || y->_outputs.front().index < 0
            || !y->input())
        return false;
    if (auto y_sv = y->peek_storage_version()) {
        if (y_sv->value.load(std::memory_order_relaxed) != 0
                || y_sv->externally_visible.load(std::memory_order_relaxed))
            return false;
    }
    auto* prod = dynamic_cast<CodeOp*>(y->input());
    if (!prod || prod == this
            || prod->fusion_role() != FusionRole::kEpilogueFusible
            || !prod->linear_epilogue_offer.active
            || prod->rematerialization_owner != 0
            || prod->requested_backend() != BackendId::Cuda)
        return false;
    const int internal = (planning_held ? 1 : 0)
        + (!prod->is_stop_grad() && prod->liveness.forward.active());
    if (y->liveness.forward.count() != internal) return false;
    if (prod->Op::_inputs.size() != 3 || prod->Op::_outputs.size() != 1
            || prod->_inputs.size() != 3 || prod->_outputs.size() != 1)
        return false;
    if (prod->_outputs[0] != y || prod->Op::_outputs[0].node != y
            || prod->Op::_outputs[0].index < 0)
        return false;
    for (size_t i = 0; i < 3; ++i) {
        if (prod->Op::_inputs[i].is_control()
                || prod->Op::_inputs[i].node != prod->_inputs[i])
            return false;
    }
    const auto& offer = prod->linear_epilogue_offer;
    if (offer.rows != cons.rows || offer.cin != cons.cin
            || offer.cout != cons.cout || offer.dtype != cons.dtype
            || offer.capture != cons.capture)
        return false;
    Var* a = prod->_inputs[0];
    Var* w = prod->_inputs[1];
    Var* b = prod->_inputs[2];
    if (!planning_held && (!a || !w || !b
            || !a->is_finished() || !w->is_finished() || !b->is_finished()))
        return false;
    auto dense_cuda = [&](Var* v) {
        return v && !v->flags.get(NodeFlags::_queued_for_free)
            && v->dtype() == out->dtype()
            && v->device_id == out->device_id
            && v->placement == out->placement
            && (!v->placement.explicit_backend
                || v->placement.device.backend == BackendId::Cuda)
            && v->is_contiguous()
            && v->storage_offset_bytes == 0
            && !v->has_dynamic_shape()
            && !v->has_unresolved_storage_layout();
    };
    if (!dense_cuda(a) || !dense_cuda(w) || !dense_cuda(b)
            || out->dtype() != offer.dtype
            || !out->is_stop_grad() || !out->is_contiguous()
            || out->storage_offset_bytes != 0
            || out->has_dynamic_shape() || out->has_unresolved_storage_layout())
        return false;
    if (a->shape.size() < 2 || w->shape.size() != 2 || b->shape.size() != 1
            || out->shape.size() != a->shape.size()
            || w->shape[0] != offer.cout || w->shape[1] != offer.cin
            || a->shape[a->shape.size() - 1] != offer.cin
            || b->shape[0] != offer.cout
            || out->shape[out->shape.size() - 1] != offer.cout
            || a->num != offer.rows * offer.cin
            || out->num != offer.rows * offer.cout)
        return false;
    for (int i = 0; i + 1 < a->shape.size(); ++i) {
        if (out->shape[i] != a->shape[i]) return false;
    }
    auto version_unchanged = [](Var* v, const StorageVersionPtr& tok, uint64 ver) {
        auto cur = v->peek_storage_version();
        if (!tok) {
            return !cur || (!cur->externally_visible.load(std::memory_order_relaxed)
                            && cur->value.load(std::memory_order_relaxed) == 0);
        }
        return cur == tok
            && !cur->externally_visible.load(std::memory_order_relaxed)
            && cur->value.load(std::memory_order_relaxed) == ver;
    };
    if (!version_unchanged(a, offer.x_ver_token, offer.x_ver)
            || !version_unchanged(w, offer.w_ver_token, offer.w_ver)
            || !version_unchanged(b, offer.b_ver_token, offer.b_ver))
        return false;
    // Rewrite atomically into the single fused cuBLASLt linear+bias+activation kernel.
    linear_epilogue_consumer.active = false;
    float32_precision = prod->float32_precision;
    backend = prod->backend;
    native_cuda_code = {};
    prepared_cuda_source = cons.fused_cuda_source;
    cached_jit_entry = nullptr;
    nvrtc_code_kernel = nullptr;
    cached_entry_backend = -1;
    cached_entry_use_int64 = -1;
    cached_entry_math_tag = -1;
    entry_cache_slot.reset();
    _inputs = {a, w, b};
    set_inputs({a, w, b});
    prod->linear_epilogue_offer.active = false;
    prod->release_inputs();
    prod->_inputs.clear();
    return true;
}

void CodeOp::graph_optimize() {
    if (!linear_epilogue_consumer.active) return;
    try_fuse_linear_epilogue(/*planning_held=*/true);
    linear_epilogue_consumer.active = false;
}

void CodeOp::run() {
    CHECK(native_cuda_code.launch);
    native_cuda_code.launch(_inputs.data(), _outputs[0], native_cuda_code);
}

void CodeOp::jit_prepare(JK& jk) {
    if (native_cuda_code.launch && execution_backend() == BackendId::Cuda) return;
    for (auto* output : _outputs)
        USER_CHECK(output->is_contiguous())
            << "CodeOp output buffers require contiguous storage";
    if (!backend.empty()) {
        if (executes_on_accelerator()) {
            auto expected = backend == "cuda" ? BackendId::Cuda
                : backend == "acl" ? BackendId::Acl
                : backend == "rocm" ? BackendId::Rocm : BackendId::Corex;
            USER_CHECK(execution_backend() == expected)
                << "code backend source is for" << backend
                << "but execution backend is" << backend_ops(execution_backend()).name;
        }
        add_jit_define(jk, "source_backend", backend);
        if (backend == "acl" && shared_data != nullptr && data.empty())
            jk << "«ACL_CONST_DATA:1";
    }

    // forward: in0 in1 in2 -> out0 out1
    // backward: in0 in1 in2 in3(pout0) in4(pout1)
    jk << "«IN_SIZE:" << JK::dec3(_inputs.size());
    for (uint i=0; i<_inputs.size(); i++) {
        //LOGir<<JK::dec3(i);
        jk << "«in" << JK::dec3(i) << "_dim:"
            << JK::dec(_inputs[i]->shape.size());
        jk << "«in" << JK::dec3(i) << "_type:"
            << _inputs[i]->dtype();
    }
    jk << "«OUT_SIZE:" << JK::dec3(_outputs.size());
    for (uint i=0; i<_outputs.size(); i++) {
        jk << "«out" << JK::dec3(i) << "_dim:"
            << JK::dec(_outputs[i]->shape.size());
        jk << "«out" << JK::dec3(i) << "_type:"
            << _outputs[i]->dtype();
    }
    uint64 flags_hash = 14695981039346656037ull;
    bool has_custom_flags = false;
    for (auto* output : _outputs) {
        if (output->loop_options) {
            for (const auto& kv : output->loop_options.data()) {
                if (kv.second && kv.first.compare(0, 6, "FLAGS:") == 0) {
                    has_custom_flags = true;
                    for (unsigned char c : kv.first) {
                        flags_hash ^= c;
                        flags_hash *= 1099511628211ull;
                    }
                    flags_hash ^= 0xffu;
                    flags_hash *= 1099511628211ull;
                }
            }
        }
    }
    if (has_custom_flags) {
        static constexpr char kHex[] = "0123456789abcdef";
        char buf[17];
        for (int i = 15; i >= 0; --i) {
            buf[i] = kHex[flags_hash & 0xfu];
            flags_hash >>= 4;
        }
        buf[16] = '\0';
        jk << "«__JT_CODE_FLAGS_HASH:" << buf;
    }
    const DataMap& d = effective_data();
    auto it_dbg = d.find("_jt_code_debug");
    if (debug_mode || (it_dbg != d.end() && it_dbg->second != 0.0)) {
        jk << "«__JT_CODE_DEBUG:1";
    }
    const bool accel = executes_on_accelerator();
    const string* prepared = accel ? prepared_cuda_source : prepared_cpu_source;
    if (prepared) {
        jk << "«HEADER:" << *prepared;
        return;
    }
    const string& header = accel ? cuda_header : cpu_header;
    const string& src = accel ? cuda_src : cpu_src;
    USER_CHECK(src.size()) << "code requires source for the selected backend";
    jk << "«HEADER:" << code_source_token(header, src);
}

} // jittor

#else // JIT

@if(@is_def(__JT_CODE_DEBUG),
#ifndef JT_CODE_DEBUG
#define JT_CODE_DEBUG 1
#endif
)
#include "ops/composite/tensor_view.h"

#pragma GCC diagnostic ignored "-Wunused-variable"

@for(i, 0, IN_SIZE,
    @if(in@i@@_dim>0,@define(in@i@@_stride@{in@i@@_dim-1},1))
)
@for(i, 0, OUT_SIZE,
    @if(out@i@@_dim>0,@define(out@i@@_stride@{out@i@@_dim-1},1))
)

// One line each: they expand inside the user's source, and a newline in an
// expansion would shift every line number reported after it.
@define(ARGS_DEF, @for(i, 0, IN_SIZE, @( in@i@@_type* __restrict__ in@i@@_p, @for(j, 0, in@i@@_dim, @(index_t in@i@@_shape@j,)))) @for(i, 0, OUT_SIZE, @( out@i@@_type* __restrict__ out@i@@_p, @for(j, 0, out@i@@_dim, @(index_t out@i@@_shape@j,)))) int __tmp)

@define(ARGS, @for(i, 0, IN_SIZE, @( in@i@@_p, @for(j, 0, in@i@@_dim, @(in@i@@_shape@j,)))) @for(i, 0, OUT_SIZE, @( out@i@@_p, @for(j, 0, out@i@@_dim, @(out@i@@_shape@j,)))) 0)

@define(VIEWS_DEF, @for(i, 0, IN_SIZE, @( jittor::TensorView<const in@i@@_type, in@i@@_dim> in@i@@_view,)) @for(i, 0, OUT_SIZE, @( jittor::TensorView<out@i@@_type, out@i@@_dim> out@i@@_view,)) int __tmp_v)

@define(VIEWS, @for(i, 0, IN_SIZE, @( in@i@@_view,)) @for(i, 0, OUT_SIZE, @( out@i@@_view,)) 0)

@define(PRECALC, @for(i, 0, IN_SIZE, @for(j, in@i@@_dim-2, -1, -1, auto in@i@@_stride@j = in@i@@_stride@{j+1} * in@i@@_shape@{j+1};)) @for(i, 0, OUT_SIZE, @for(j, out@i@@_dim-2, -1, -1, auto out@i@@_stride@j = out@i@@_stride@{j+1} * out@i@@_shape@{j+1};)))

@alias(out, out0)
#undef out

@HEADER

#define out out0

namespace jittor {

void CodeOp::jit_run() {
    @if(@is_def(ACL_CONST_DATA),
        const DataMap& data = this->effective_data();
        (void)data;
    ,
        if (this->shared_data && this->data.empty()) {
            this->data = *this->shared_data;
        }
    )
    // define inputs
    @for(i, 0, IN_SIZE,
        auto in@i = _inputs[@i];
        auto* __restrict__ in@i@@_p = _inputs[@i]->ptr<in@i@@_type>();
        @for(j, 0, in@i@@_dim, index_t in@i@@_shape@j = _inputs[@i]->shape[@j];)
    )
    // define outputs
    @for(i, 0, OUT_SIZE,
        auto out@i = _outputs[@i];
        auto* __restrict__ out@i@@_p = _outputs[@i]->ptr<out@i@@_type>();
        @for(j, 0, out@i@@_dim, index_t out@i@@_shape@j = _outputs[@i]->shape[@j];)
    )

    @PRECALC
    // define tensor views
    @for(i, 0, IN_SIZE,
        @if(in@i@@_dim==0,
            @(jittor::TensorView<const in@i@@_type, 0> in@i@@_view{in@i@@_p};),
            @(jittor::TensorView<const in@i@@_type, in@i@@_dim> in@i@@_view;
              in@i@@_view.ptr = in@i@@_p;
              if (in@i->storage_strides.size()) {
                  @for(j, 0, in@i@@_dim,
                      in@i@@_view.shape[@j] = in@i@@_shape@j;
                      in@i@@_view.stride[@j] = in@i->storage_stride(@j);
                  )
              } else {
                  @for(j, 0, in@i@@_dim,
                      in@i@@_view.shape[@j] = in@i@@_shape@j;
                      in@i@@_view.stride[@j] = in@i@@_stride@j;
                  )
              })
        )
        (void)in@i@@_view;
    )
    @for(i, 0, OUT_SIZE,
        @if(out@i@@_dim==0,
            @(jittor::TensorView<out@i@@_type, 0> out@i@@_view{out@i@@_p};),
            @(jittor::TensorView<out@i@@_type, out@i@@_dim> out@i@@_view;
              out@i@@_view.ptr = out@i@@_p;
              @for(j, 0, out@i@@_dim,
                  out@i@@_view.shape[@j] = @if(@j==0, out@i@@_shape0 < 0 ? -out@i@@_shape0 : out@i@@_shape0, out@i@@_shape@j);
                  out@i@@_view.stride[@j] = out@i@@_stride@j;
              ))
        )
        (void)out@i@@_view;
    )
#ifdef JIT_cuda
#if defined(IS_ROCM)
    hipStream_t jt_stream = reinterpret_cast<hipStream_t>(
        backend_stream({BackendId::Rocm, current_device()}, BackendStreamKind::Compute).handle);
    (void)jt_stream;
#elif defined(IS_CUDA)
    cudaStream_t jt_stream = reinterpret_cast<cudaStream_t>(
        backend_stream({accelerator_backend_id(), current_device()}, BackendStreamKind::Compute).handle);
    (void)jt_stream;
#endif
#endif

    {
        @CODE
    }
#ifdef JIT_cuda
#ifdef JT_CODE_DEBUG
#if defined(IS_ROCM)
    {
        hipError_t __jt_dbg_err = hipGetLastError();
        CHECK(__jt_dbg_err == hipSuccess)
            << "[jt.code debug] HIP launch error: " << hipGetErrorString(__jt_dbg_err);
        __jt_dbg_err = hipDeviceSynchronize();
        CHECK(__jt_dbg_err == hipSuccess)
            << "[jt.code debug] HIP device error: " << hipGetErrorString(__jt_dbg_err);
    }
#elif defined(IS_CUDA)
    {
        cudaError_t __jt_dbg_err = cudaGetLastError();
        CHECK(__jt_dbg_err == cudaSuccess)
            << "[jt.code debug] CUDA launch error: " << cudaGetErrorString(__jt_dbg_err);
        __jt_dbg_err = cudaDeviceSynchronize();
        CHECK(__jt_dbg_err == cudaSuccess)
            << "[jt.code debug] CUDA device error: " << cudaGetErrorString(__jt_dbg_err);
    }
#endif
#endif
#endif
}

} // jittor

#endif // JIT
