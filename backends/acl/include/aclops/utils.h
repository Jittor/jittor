#pragma once
#include <algorithm>
#include <memory>
#include <unordered_map>
#include <string>
#include <acl/acl.h>
#include <acl/acl_op_compiler.h>
#include <Python.h>
#include <pystate.h>
#include "type/nano_string.h"
#include "mem/allocator.h"
#include "aclnn/aclnn.h"

namespace jittor
{
    struct Var;
    aclDataType get_dtype(NanoString s);

    // Only for value transport. Arithmetic must retain its numeric dtype.
    bool acl_complex_layout(const Var* v, bool write = false);
    // Planning can precede allocation. At launch, also require live storage.
    bool acl_float_lane_layout(const Var* v, bool write, bool allocated);
    aclDataType acl_payload_dtype(const Var* v);

    // CANN SoC identity, queried once per process. The inference series
    // (Ascend310*) has a smaller op package: no DT_BFLOAT16 kernels, and a
    // cube unit that cannot run FP32 with KEEP_DTYPE.
    const char* acl_soc_name();
    EXTERN_LIB bool acl_soc_supports_bfloat16();
    bool acl_soc_supports_fp32_cube();
    EXTERN_LIB bool acl_soc_supports_scatter_add_name(const char* soc);
    bool acl_soc_supports_scatter_add();
    // Fails unless FP32 cube math can run on this SoC or the caller opted
    // into down-conversion, so matmul/bmm/conv report the opt-in identically.
    void acl_check_fp32_cube(int cube_math_type, NanoString dtype, const char* op_name);

    aclError CreateAclTensor(const std::vector<int64_t> &shape, void *deviceAddr, int64_t size,
                             aclDataType dataType, aclTensor **tensor, bool use_nchw = false, const Var* storage = nullptr);

    aclError CreateFakeTransAclTensor(std::vector<int64_t> &shape, void *deviceAddr, int64_t size,
                                      aclDataType dataType, aclTensor **tensor, bool use_nchw = false, const Var* storage = nullptr);

    // CANN takes ownership of each member on successful list creation.
    // Detach exactly those slots before cleanupDesc can recycle them. On
    // failure the runner still owns every descriptor.
    using AclTensorListPtr = std::unique_ptr<aclTensorList, decltype(&aclDestroyTensorList)>;
    inline AclTensorListPtr take_tensor_list(aclTensorList *list,
                                            std::vector<aclTensor *> &slots,
                                            size_t first = 0)
    {
        USER_CHECK(list != nullptr) << "ACL tensor list creation failed";
        std::fill(slots.begin() + first, slots.end(), nullptr);
        return AclTensorListPtr(list, aclDestroyTensorList);
    }

    using AclIntArrayPtr = std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)>;
    inline AclIntArrayPtr make_acl_int_array(const std::vector<int64_t> &values)
    {
        AclIntArrayPtr array(aclCreateIntArray(values.data(), values.size()), aclDestroyIntArray);
        USER_CHECK(array != nullptr) << "ACL integer array creation failed";
        return array;
    }

    // Descriptor recycling for the per-operator launch path.
    //
    // AcquireAclTensor takes a descriptor out of the caller's pool and rewrites
    // *every* field of it through aclInitTensor -- view dims, rank, dtype,
    // strides, offset, format, storage dims and data pointer -- so a recycled
    // object cannot carry a shape, a dtype or an address from the operator that
    // used it last. There is no cache key and nothing is matched: the pool only
    // removes the aclCreateTensor/aclDestroyTensor pair. A rank-0 descriptor is
    // always built fresh, because CANN reads viewDimsNum == 0 as "leave the
    // view alone". RecycleAclTensor returns a descriptor to the pool; it
    // accepts any aclTensor, including one built by CreateAclTensor.
    aclError AcquireAclTensor(std::vector<aclTensor *> &pool,
                              const std::vector<int64_t> &shape, void *deviceAddr, int64_t size,
                              aclDataType dataType, aclTensor **tensor, bool use_nchw = false,
                              const Var* storage = nullptr);
    aclError AcquireAclTensorLayout(std::vector<aclTensor *> &pool,
                                    const int64_t *shape, size_t rank, aclDataType dataType,
                                    const int64_t *strides, aclFormat format,
                                    const int64_t *storage_dims, size_t storage_rank,
                                    void *deviceAddr, aclTensor **tensor);
    aclError AcquireFakeTransAclTensor(std::vector<aclTensor *> &pool,
                                       std::vector<int64_t> &shape, void *deviceAddr, int64_t size,
                                       aclDataType dataType, aclTensor **tensor, bool use_nchw = false,
                                       const Var* storage = nullptr);
    void RecycleAclTensor(std::vector<aclTensor *> &pool, aclTensor *tensor);

    struct ScopedDeviceScratch
    {
        Allocator *alloc = nullptr;
        void *ptr = nullptr;
        size_t size = 0;
        size_t allocation = 0;

        void init(Allocator *a, size_t bytes, const char *label = "ACL")
        {
            alloc = a;
            size = bytes;
            if (size > 0)
            {
                ptr = alloc->alloc(size, allocation);
                INTERNAL_ASSERT(ptr != nullptr)
                    << label << ": failed to allocate device scratch (" << size << " bytes)";
            }
        }
        ~ScopedDeviceScratch()
        {
            if (!ptr || !alloc)
                return;
            if (PREDICT_BRANCH_NOT_TAKEN(capture_held_frees != nullptr)
                && hold_free_for_capture(alloc, ptr, size, allocation))
                return;
            alloc->free(ptr, size, allocation);
        }
    };

    struct ScopedRecycledTensor
    {
        std::vector<aclTensor *> *pool = nullptr;
        aclTensor *tensor = nullptr;
        ~ScopedRecycledTensor()
        {
            if (pool && tensor)
                RecycleAclTensor(*pool, tensor);
        }
    };

    struct ScopedIntArrayGuard
    {
        aclIntArray *&ref;
        ~ScopedIntArrayGuard()
        {
            if (ref)
                aclDestroyIntArray(ref);
        }
    };
}
