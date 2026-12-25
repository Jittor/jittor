#include <acl/acl.h>
#include "acl_jittor.h"
#include "core/var.h"
#include "aclnn/aclnn.h"
#include "aclnnop/level2/aclnn_sort.h"
#include "sort_op_acl.h"

namespace jittor {
SortOpRunner::SortOpRunner()
    : BaseOpRunner("Sort"), stable(false), dim(-1), descending(false) {
    use_nchw = false;
}
SortOpRunner::SortOpRunner(bool stable, int64_t dim, bool descending)
    : BaseOpRunner("Sort"), stable(stable), dim(dim), descending(descending) {
    use_nchw = false;
}
void SortOpRunner::executeOp(AclOpRegistry::const_iterator &it) {
    ret = aclnnSortGetWorkspaceSize(
        inputTensors[0], stable, dim, descending,
        outputTensors[0], outputTensors[1], &workspaceSize, &executor);
    launch(ret, aclnnSort, true);
}

ArgsortOpRunner::ArgsortOpRunner() : BaseOpRunner("Argsort") {
    use_nchw = false;
}
void ArgsortOpRunner::executeOp(AclOpRegistry::const_iterator &it) {
    auto attr = dynamic_cast<ArgsortAttr *>(op_attr.get());
    USER_CHECK(attr != nullptr) << "Argsort requires ArgsortAttr";
    ret = aclnnArgsortGetWorkspaceSize(
        inputTensors[0], attr->dim, attr->descending,
        outputTensors[0], &workspaceSize, &executor);
    launch(ret, aclnnArgsort, true);
}

KthvalueOpRunner::KthvalueOpRunner() : BaseOpRunner("Kthvalue") {
    use_nchw = false;
}
void KthvalueOpRunner::executeOp(AclOpRegistry::const_iterator &it) {
    auto attr = dynamic_cast<KthvalueAttr *>(op_attr.get());
    USER_CHECK(attr != nullptr) << "Kthvalue requires KthvalueAttr";
    ret = aclnnKthvalueGetWorkspaceSize(
        inputTensors[0], attr->k, attr->dim, attr->keepdim,
        outputTensors[0], outputTensors[1], &workspaceSize, &executor);
    launch(ret, aclnnKthvalue, true);
}

MedianOpRunner::MedianOpRunner() : BaseOpRunner("Median") {
    use_nchw = false;
}
void MedianOpRunner::executeOp(AclOpRegistry::const_iterator &it) {
    ret = aclnnMedianGetWorkspaceSize(
        inputTensors[0], outputTensors[0], &workspaceSize, &executor);
    launch(ret, aclnnMedian, true);
}

MedianDimOpRunner::MedianDimOpRunner() : BaseOpRunner("MedianDim") {
    use_nchw = false;
}
void MedianDimOpRunner::executeOp(AclOpRegistry::const_iterator &it) {
    auto attr = dynamic_cast<MedianAttr *>(op_attr.get());
    USER_CHECK(attr != nullptr) << "MedianDim requires MedianAttr";
    ret = aclnnMedianDimGetWorkspaceSize(
        inputTensors[0], attr->dim, attr->keepdim,
        outputTensors[0], outputTensors[1], &workspaceSize, &executor);
    launch(ret, aclnnMedianDim, true);
}

SearchSortedOpRunner::SearchSortedOpRunner() : BaseOpRunner("SearchSorted") {
    use_nchw = false;
}
void SearchSortedOpRunner::executeOp(AclOpRegistry::const_iterator &it) {
    auto attr = dynamic_cast<SearchSortedAttr *>(op_attr.get());
    USER_CHECK(attr != nullptr) << "SearchSorted requires SearchSortedAttr";
    ret = aclnnSearchSortedGetWorkspaceSize(
        inputTensors[0], inputTensors[1], attr->outInt32, attr->right,
        nullptr, outputTensors[0], &workspaceSize, &executor);
    launch(ret, aclnnSearchSorted, true);
}

Unique2OpRunner::Unique2OpRunner() : BaseOpRunner("Unique2") {
    use_nchw = false;
}
void Unique2OpRunner::executeOp(AclOpRegistry::const_iterator &it) {
    auto attr = dynamic_cast<Unique2Attr *>(op_attr.get());
    USER_CHECK(attr != nullptr) << "Unique2 requires Unique2Attr";
    ret = aclnnUnique2GetWorkspaceSize(
        inputTensors[0], attr->sorted, attr->returnInverse, attr->returnCounts,
        outputTensors[0], outputTensors[1], outputTensors[2],
        &workspaceSize, &executor);
    launch(ret, aclnnUnique2, true);
    auto sync_ret = aclrtSynchronizeStream(aclstream);
    if (sync_ret != ACL_SUCCESS)
        LOGf << name << ": aclrtSynchronizeStream failed: " << sync_ret;
    int64_t *view_dims = nullptr;
    uint64_t view_ndim = 0;
    auto shape_ret = aclGetViewShape(outputTensors[0], &view_dims, &view_ndim);
    int64_t unique_len = 0;
    if (shape_ret == ACL_SUCCESS && view_dims != nullptr && view_ndim >= 1) {
        unique_len = view_dims[0];
    }
    delete[] view_dims;
    if (out_.size() >= 4 && out_[3] && out_[3]->mem_ptr) {
        auto cp_ret = aclrtMemcpy(
            out_[3]->mem_ptr, sizeof(int64_t),
            &unique_len, sizeof(int64_t), ACL_MEMCPY_HOST_TO_DEVICE);
        if (cp_ret != ACL_SUCCESS)
            LOGf << name << ": aclrtMemcpy unique_len failed: " << cp_ret;
    }
}
}
