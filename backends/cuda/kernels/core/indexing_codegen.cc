#include "indexing_codegen.h"
#include "ops/composite/getitem_op.h"
#include "ops/composite/setitem_op.h"
#include "codegen/opt/kernel_ir.h"
#include "runtime/backend.h"
#include "utils/str_utils.h"
#include <climits>

namespace jittor {

#ifdef IS_ROCM
// Dense aligned row gathers on ROCm benefit from grouping contiguous vector
// reads into one row. This is a copy route only:
// GetitemOp still owns the view/gradient contract, negative indices and faults.
static int rocm_vector_row_group(GetitemOp* op, int& pack_bytes) {
    if (op->execution_backend() != BackendId::Rocm || op->storage_view
        || op->outputs().size() != 1 || op->first_oid_of_var != 0
        || op->var_dim < 1 || op->i_to_vs.size() < 2 || op->i_to_vs[0] != 0)
        return 0;
    auto* input = op->inputs().front();
    auto* output = op->outputs().front();
    if (!op->vs.slices[0].is_var()) return 0;
    auto* index = op->vs.slices[0].var;
    if ((index->dtype() != ns_int32 && index->dtype() != ns_int64)
        || index->shape.size() != op->var_dim || index->num <= 0 || index->num > INT_MAX
        || input->num <= 0 || output->num <= 0 || input->shape[0] <= 0
        || !input->is_contiguous() || !output->is_contiguous() || !index->is_contiguous()
        || input->storage_offset_bytes % 16 || output->storage_offset_bytes % 16)
        return 0;
    // The index prefix and the dense source suffix are in output storage
    // order, so flattening the prefix requires no coordinate decoding.
    const int index_rank = index->shape.size();
    if (op->i_to_o[0] != -1 || op->o_shape.size() != input->shape.size() - 1 + index_rank)
        return 0;
    for (int i = 0; i < index_rank; ++i)
        if (op->o_shape[i] != index->shape[i]) return 0;
    for (int i = 1; i < input->shape.size(); ++i)
        if (op->i_to_vs[i] != -1 || op->i_to_o[i] != i - 1 + index_rank) return 0;
    const int64 row = input->num / input->shape[0];
    if (input->storage_stride(0) != row || row > 1024 / input->dsize()) return 0;
    const int64 row_bytes = row * input->dsize();
    // Short rows are also useful to pack: assigning one lane to the
    // entire row avoids repeating the same checked index in adjacent lanes.
    // Keep enough independent rows to populate the device with 256-thread
    // blocks, and leave irregular widths on the original scalar scheduler.
    if (row_bytes == 8 || row_bytes == 16) {
        pack_bytes = int(row_bytes);
        return index->num >= 128 * 256 ? 1 : 0;
    }
    if (row_bytes < 128 || row_bytes % 16) return 0;
    pack_bytes = 16;
    int group = 1;
    while (group * 2 <= row_bytes / 16) group *= 2;
    return index->num >= 128 * (256 / group) ? group : 0;
}
#endif

void cuda_indexing_optimize(Op* op, NanoVector o_shape, string& src) {
    auto jd = op->get_jit_define();
    map<string,string> jd_map(jd.begin(), jd.end());

    KernelIR main(src);
    auto& func = main.children.back()->children.back();
    // auto& loop = func->children.back();

    func->push_back("void slice_func() {}", &func->before);

    auto& new_func = func->before.back();
    // auto new_func = func->before.back()->move_out();

    new_func->attrs[kir::dtype] = "static __global__ void";
    // LOGir << main.to_string();
    src = main.to_string();
    string arg_call = "";
    const char* tname[] = {"threadIdx.x", "threadIdx.y", "threadIdx.z", "blockIdx.x", "blockIdx.y", "blockIdx.z"};
    const char* tname2[] = {"blockDim.x", "blockDim.y", "blockDim.z", "gridDim.x", "gridDim.y", "gridDim.z"};
    for (auto& ir : func->children) {
        if (ir->type == KernelIRType::define) {
            string& rvalue = ir->require_attr(kir::rvalue);
            string& lvalue = ir->require_attr(kir::lvalue);
            string& dtype = ir->require_attr(kir::dtype);
            if (startswith(rvalue, "input")
                || startswith(rvalue, "output")
                || startswith(rvalue, "vs.")
                || rvalue.back() == ')'
                || rvalue.back() == ']')
            {
                if (dtype == "auto")
                    LOGvvvv << "keep" << rvalue;
                else {
                    LOGvvvv << "args" << rvalue;
                    if (arg_call.size()) arg_call += ", ";
                    arg_call += lvalue;
                    LOGvvvv << dtype+" "+lvalue;
                    new_func->push_back(dtype+" "+lvalue+";", &new_func->inner);
                }
            } else {
                LOGvvvv << "move" <<rvalue;
                new_func->push_back(ir->clone());
            }
        }
    }
    // The loop nest has to be the last statement in `jit_run`: it is moved
    // into the kernel wholesale, so anything appended after it is moved in its
    // place and then rewritten as though it were a loop. That arrives three
    // lines below as `l->inner.size() == 3` failing with "Something wrong",
    // which names neither the file nor the edit that caused it. Say it here,
    // where the assumption actually lives.
    ASSERT(func->children.size() &&
           func->children.back()->type == KernelIRType::loop)
        << "the CUDA indexing pass moves the last statement of jit_run into the"
        << "kernel and requires it to be the loop nest, but found"
        << (func->children.size()
                ? to_string(func->children.back()->type) : "nothing")
        << "-- a statement emitted after the loop in getitem_op.cc or"
        << "setitem_op.cc has to be guarded with @if(@is_def(JIT_cpu), ...)";
#ifdef IS_ROCM
    auto vector_gather = jd_map.find("RG");
    if (vector_gather != jd_map.end()) {
        // The contiguous trailing dimensions live in one aligned byte row.
        // Preserve values bit for bit (including 64-bit integers and NaNs).
        const int group = std::stoi(vector_gather->second);
        const int rows_per_block = 256 / group;
        const int pack = jd_map.count("RP") ? std::stoi(jd_map.at("RP")) : 16;
        const string groups = S(group), rpb = S(rows_per_block), bytes = S(pack);
        string rows = "int64(oshape0)";
        for (int i = 1; i < std::stoi(jd_map.at("VD")); ++i)
            rows += " * oshape" + S(i);
        new_func->attrs[kir::dtype] = "static __global__ __launch_bounds__(256) void";
        func->children.back()->erase();
        auto body = std::make_unique<KernelIR>();
        body->attrs[kir::raw] = "1";
        body->attrs[kir::code] = (group == 1 ? "const int64 row_bytes = " + bytes + ";"
            : "const int64 row_bytes = int64(istride0) * sizeof(*ip);") + string(
            "\nconst auto* source = reinterpret_cast<const char*>(ip);"
            "\nauto* destination = reinterpret_cast<char*>(op);"
            "\nconst bool aligned = (reinterpret_cast<uint64>(source) % ") + bytes + " == 0) &&"
            " (reinterpret_cast<uint64>(destination) % " + bytes + " == 0);"
            "\nfor (int64 row = int64(blockIdx.x) * " + rpb + " + threadIdx.x / " + groups + ";"
            " row < " + rows + "; row += int64(gridDim.x) * " + rpb + ") {"
            "\n  const int64 at = bounded_index(int64(vp0[row]), ishape0, 0, device_fault);"
            "\n  for (int64 offset = " + bytes + " * (threadIdx.x % " + groups + ");"
            " offset < row_bytes; offset += " + S(pack*group) + ") {"
            "\n    const char* a = source + at * row_bytes + offset;"
            "\n    char* b = destination + row * row_bytes + offset;"
            "\n    if (aligned) __builtin_memcpy(__builtin_assume_aligned(b, " + bytes + "), __builtin_assume_aligned(a, " + bytes + "), " + bytes + ");"
            "\n    else __builtin_memcpy(b, a, " + bytes + ");"
            "\n  }\n}\nreturn;\n";
        new_func->push_back(std::move(body));
        func->push_back("unsigned grid_dim = std::min<int64>(65535, (" + rows + " + " +
            S(rows_per_block-1) + ") / " + rpb + ");");
        func->push_back("slice_func<<<grid_dim, 256>>>("+arg_call+");");
        src = main.to_string();
        return;
    }
#endif
    new_func->push_back(func->children.back()->move_out());
    auto& loop = new_func->children.back();
    if (op->execution_backend() == BackendId::Cuda && jd_map["OP"] == "void"
            && jd_map["Ti"] == jd_map["Td"] && !jd_map.count("CONST_VAL")) {
        // The host checks the actual strides and pointers after allocation.
        // Other assignments continue through the generated scatter below.
        func->push_back("if (try_packed_slice_write<index_t>(out, data, vs, op, dp)) return;");
    }
    if (op->execution_backend() == BackendId::Cuda && jd_map["OP"] == "add"
            && !jd_map.count("CONST_VAL")
            && jd_map["Ti"] == jd_map["Td"]
            && (jd_map["Ti"] == "float32" || jd_map["Ti"] == "bfloat16" || jd_map["Ti"] == "float16")
            && jd_map.count("IDIM") && jd_map.count("ODIM")
            && jd_map.count("FOV") && jd_map.count("VD")
            && jd_map.count("IV0") && jd_map.count("IO0") && jd_map.count("VS0")
            && jd_map.count("VST0")
            && (jd_map["VST0"] == "int64" || jd_map["VST0"] == "int32")
            && jd_map["FOV"] == "0" && jd_map["IV0"] == "0" && jd_map["IO0"] == "-1") {
        const int idim = std::stoi(jd_map["IDIM"]);
        const int odim = std::stoi(jd_map["ODIM"]);
        const int vd = std::stoi(jd_map["VD"]);
        // SetitemOp::infer_shape merges adjacent trailing identity dims into one
        // loop axis (marking merged dims with IVk == -2 and sharing IOk with the
        // previous axis) and clears BMASK bits on singleton dims. Validate the
        // optimized loop structure here; try_fast_row_scatter_add enforces exact
        // physical shapes, contiguity, and full-identity trailing VarSlices.
        bool row_scatter_ok = (idim >= 2 && odim >= 2 && vd >= 1 && vd <= 30 && odim > vd);
        if (row_scatter_ok) {
            const uint64_t expected_vs0 = (1ull << vd) - 1ull;
            if (std::stoull(jd_map["VS0"]) != expected_vs0)
                row_scatter_ok = false;
        }
        int next_io = vd;
        for (int k = 1; row_scatter_ok && k < idim; ++k) {
            const string iv_key = "IV" + S(k);
            const string io_key = "IO" + S(k);
            if (!jd_map.count(iv_key) || !jd_map.count(io_key)) {
                row_scatter_ok = false;
                break;
            }
            const string& iv = jd_map[iv_key];
            const string& io = jd_map[io_key];
            if (iv == "-1" && io == S(next_io)) {
                ++next_io;
            } else if (k > 1 && iv == "-2" && io == S(next_io - 1)) {
                // Adjacent identity trailing dim merged by infer_shape.
            } else {
                row_scatter_ok = false;
            }
        }
        if (row_scatter_ok && next_io == odim) {
            func->push_back("if (try_fast_row_scatter_add<index_t, Ti, VST0>(out, data, vs, op, dp, vp0, device_fault)) return;");
        }
    }
    int no = o_shape.size();
    STACK_ALLOC(KernelIR*, loops, no);
    if (!no) {
        func->push_back("slice_func<<<1,1>>>("+arg_call+");");
    } else {
        bool has_zero = 0;
        loops[0] = loop.get();
        for (int i=1; i<no; i++)
            loops[i] = loops[i-1]->children.back().get();
        for (int i=0; i<no; i++) {
            auto l = loops[i];
            ASSERT(l->inner.size() == 3);
            auto lo = l->find_define("LO"+S(i));
            ASSERT(lo);
            auto loi = std::stoi(lo->require_attr(kir::rvalue));
            if (loi>>7) has_zero = 1;
            string tid = "";
            string tnum = "";
            for (int j=0; j<6; j++) {
                if ((loi>>j)&1) {
                    if (tid.size()) {
                        tid += string("+")+tnum+"*"+tname[j];
                        tnum += string("*")+tname2[j];
                    } else {
                        tid = string("int64(")+tname[j]+")";
                        tnum = string("int64(")+tname2[j]+")";
                    }
                }
            }
            if (!tid.size()) {
                continue;
            }
            if (loi&(1<<6)) {
                l->attrs[kir::dtype] = "int64";
                l->inner.at(0)->require_attr(kir::dtype) = "int64";
                l->inner.at(0)->require_attr(kir::rvalue) = tid;
                l->inner.at(2)->require_attr(kir::code) = "i"+S(i)+"+="+tnum+";";
            } else {
                // no need for
                while (l->inner.size())
                    l->inner.at(0)->erase();
                l->push_front("index_t i"+S(i)+" = "+tid+";");
            }
        }
        if (!has_zero) {
            func->push_back("int no = o_shape.size();");
            func->push_back("STACK_ALLOC(int,masks,no);");
            func->push_back("int tdims[6];");
            func->push_back("cuda_loop_schedule(o_shape, masks, tdims);");
            func->push_back("dim3 grid_dim(tdims[3],tdims[4],tdims[5]);");
            func->push_back("dim3 block_dim(tdims[0],tdims[1],tdims[2]);");
            func->push_back("slice_func<<<grid_dim, block_dim>>>("+arg_call+");");
        }
    }
    src = main.to_string();
}


static void append_cuda_indexing_key(NanoVector shape, JK& key) {
    int count = shape.size();
    STACK_ALLOC(int, masks, count);
    int dimensions[6];
    cuda_loop_schedule(shape, masks, dimensions);
    for (int i = 0; i < count; ++i)
        key << "«LO" << JK::dec(i) << '=' << JK::hex(masks[i]);
}

void GetitemOp::configure_accelerator_codegen(Codegen& codegen) {
    codegen.fragment = [](Op* op, JK& key) {
        auto* indexing = static_cast<GetitemOp*>(op);
        if (indexing->can_fast_cuda_gather()) return;
        indexing->GetitemOp::jit_prepare(key);
#ifdef IS_ROCM
        int pack_bytes = 16;
        if (int group = rocm_vector_row_group(indexing, pack_bytes)) {
            key << "«RG=" << JK::hex(group);
            if (pack_bytes != 16) key << "«RP=" << JK::hex(pack_bytes);
            return;
        }
#endif
        append_cuda_indexing_key(indexing->o_shape, key);
    };
    codegen.optimize = [](Op* op, string& source) {
        cuda_indexing_optimize(op, static_cast<GetitemOp*>(op)->o_shape, source);
    };
}

void SetitemOp::configure_accelerator_codegen(Codegen& codegen) {
    codegen.fragment = [](Op* op, JK& key) {
        auto* indexing = static_cast<SetitemOp*>(op);
        indexing->SetitemOp::jit_prepare(key);
        append_cuda_indexing_key(indexing->o_shape, key);
    };
    codegen.optimize = [](Op* op, string& source) {
        cuda_indexing_optimize(op, static_cast<SetitemOp*>(op)->o_shape, source);
    };
}
} // namespace jittor
