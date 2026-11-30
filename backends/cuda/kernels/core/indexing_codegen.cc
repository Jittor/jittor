#include "indexing_codegen.h"
#include "ops/composite/getitem_op.h"
#include "ops/composite/setitem_op.h"
#include "codegen/opt/kernel_ir.h"
#include "utils/str_utils.h"

namespace jittor {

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
    new_func->push_back(func->children.back()->move_out());
    auto& loop = new_func->children.back();
    if (op->execution_backend() == BackendId::Cuda && jd_map["OP"] == "void"
            && jd_map["Ti"] == jd_map["Td"] && !jd_map.count("CONST_VAL")) {
        // The host checks the actual strides and pointers after allocation.
        // Other assignments continue through the generated scatter below.
        func->push_back("if (try_packed_slice_write<index_t>(out, data, vs, op, dp)) return;");
    }
    if (op->execution_backend() == BackendId::Cuda && jd_map["OP"] == "add"
            && jd_map["Ti"] == "float32" && jd_map["Td"] == "float32"
            && !jd_map.count("CONST_VAL")
            && jd_map["IDIM"] == "2" && jd_map["ODIM"] == "2"
            && jd_map["BMASK"] == "3"
            && jd_map["IV0"] == "0" && jd_map["IO0"] == "-1" && jd_map["VS0"] == "1"
            && jd_map["IV1"] == "-1" && jd_map["IO1"] == "1"
            && (jd_map["VST0"] == "int64" || jd_map["VST0"] == "int32")) {
        func->push_back("if (try_fast_row_scatter_add<index_t, VST0>(out, data, vs.slices[0].var, op, dp, device_fault)) return;");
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
                        tid = tname[j];
                        tnum = tname2[j];
                    }
                }
            }
            if (!tid.size()) {
                continue;
            }
            if (loi&(1<<6)) {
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
