#include "linalg_op_acl.h"
#include "core/var.h"
#include "runtime/graph_capture.h"
#include <aclnnop/aclnn_linalg_qr.h>
#include <aclnnop/aclnn_slogdet.h>
#include <aclnnop/aclnn_svd.h>
#include <aclnnop/aclnn_triangular_solve.h>

namespace jittor {

namespace {

// CANN runs one SVD batch serially on an AI CPU. Each independent chunk
// writes a disjoint contiguous range. Drain before releasing descriptors,
// including when a later query or launch throws.
struct SvdChunk {
    aclrtStream stream = nullptr;
    aclTensor *a = nullptr, *u = nullptr, *s = nullptr, *v = nullptr;

    ~SvdChunk() {
        if (stream) {
            aclrtSynchronizeStream(stream);
            aclrtDestroyStream(stream);
        }
        for (auto* t : {a, u, s, v})
            if (t) aclDestroyTensor(t);
    }

    void join() {
        CHECK(aclrtSynchronizeStream(stream) == ACL_SUCCESS) << "ACL SVD stream failed";
        CHECK(aclrtDestroyStream(stream) == ACL_SUCCESS) << "ACL SVD stream destruction failed";
        stream = nullptr;
    }
};

void chunk_tensor(Var* var, vector<int64_t> shape, int64_t start, int64_t count,
                  aclTensor** result) {
    USER_CHECK(var->dtype() == ns_float32 && var->is_contiguous()) << "Expected dense FP32 SVD buffer";
    auto stride = var->size / shape.front();
    shape.front() = count;
    auto* ptr = static_cast<char*>(var->mem_ptr) + start * stride;
    CHECK(CreateAclTensor(shape, ptr, count * stride, ACL_FLOAT, result) == ACL_SUCCESS)
        << "Cannot create ACL SVD batch descriptor";
}

}

void SvdOpRunner::executeOp(AclOpRegistry::const_iterator &it) {
    // CANN returns V in columns. A rectangular full decomposition is
    // distinguished by the longer side's extra columns.
    const auto& u = outputShapes[0];
    const auto& s = outputShapes[1];
    const auto& v = outputShapes[2];
    bool full = u.back() > s.back() || v.back() > s.back();
    const auto& a = inputShapes[0];
    constexpr int lanes = 4;
    if (a.size() == 3 && a[0] >= lanes && s.back() >= 32 && in_[0]->is_contiguous()
            && !acl_graph_capture_active() && !graph_capture_active()) {
        CHECK(aclrtSynchronizeStream(aclstream) == ACL_SUCCESS) << "ACL SVD input stream failed";
        SvdChunk chunks[lanes];
        for (int i = 0; i < lanes; ++i) {
            auto& part = chunks[i];
            int64_t start = i * a[0] / lanes;
            int64_t count = (i + 1) * a[0] / lanes - start;
            chunk_tensor(in_[0], a, start, count, &part.a);
            chunk_tensor(out_[0], u, start, count, &part.u);
            chunk_tensor(out_[1], s, start, count, &part.s);
            chunk_tensor(out_[2], v, start, count, &part.v);
            ret = aclnnSvdGetWorkspaceSize(part.a, full, vectors, part.s, part.u,
                part.v, &workspaceSize, &executor);
            checkRet(ret);
            if (!workspaceSize) {
                CHECK(aclrtCreateStream(&part.stream) == ACL_SUCCESS) << "ACL SVD stream creation failed";
            }
            launch(ret, it->second.launcher(), !part.stream, part.stream);
        }
        for (auto& part : chunks)
            if (part.stream) part.join();
        return;
    }
    ret = aclnnSvdGetWorkspaceSize(inputTensors[0], full, vectors,
        outputTensors[1], outputTensors[0], outputTensors[2], &workspaceSize, &executor);
    launch(ret, it->second.launcher(), true);
}

void LinalgQrOpRunner::executeOp(AclOpRegistry::const_iterator &it) {
    ret = aclnnLinalgQrGetWorkspaceSize(inputTensors[0], 0, outputTensors[0],
        outputTensors[1], &workspaceSize, &executor);
    launch(ret, it->second.launcher(), true);
}

void TriangularSolveOpRunner::executeOp(AclOpRegistry::const_iterator &it) {
    ret = aclnnTriangularSolveGetWorkspaceSize(inputTensors[0], inputTensors[1],
        true, false, false, outputTensors[0], outputTensors[1], &workspaceSize, &executor);
    launch(ret, it->second.launcher(), true);
}

void SlogdetOpRunner::executeOp(AclOpRegistry::const_iterator &it) {
    ret = aclnnSlogdetGetWorkspaceSize(inputTensors[0], outputTensors[0],
        outputTensors[1], &workspaceSize, &executor);
    launch(ret, it->second.launcher(), true);
}

}
