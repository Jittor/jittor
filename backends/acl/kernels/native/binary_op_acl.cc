#include <acl/acl.h>
#include <acl/acl_op_compiler.h>
#include <Python.h>
#include <pystate.h>
#include <algorithm>
#include <queue>
#include <set>
#include "core/common.h"
#include "core/op.h"
#include "acl_jittor.h"
#include "ops/composite/random_op.h"
#include "ops/reduce_op.h"
#include "ops/binary_op.h"
#include "ops/broadcast_to_op.h"
#include "ops/composite/transpose_op.h"
#include "ops/composite/array_op.h"
#include "ops/composite/code_op.h"
#include "core/fused_op.h"
#include "ops/unary_op.h"
#include "ops/ternary_op.h"
#include "core/executor.h"
#include "runtime/device.h"
#include "mem/allocator.h"
#include "codegen/op_compiler.h"
#include "ops/op_register.h"
#include "codegen/opt/tuner_manager.h"
#include "utils/str_utils.h"
#include "aclnn/aclnn.h"
#include "binary_op_acl.h"
#include <aclnnop/aclnn_reciprocal.h>
#include <aclnnop/aclnn_rsub.h>
#include <aclnnop/aclnn_lt_scalar.h>
#include <aclnnop/aclnn_le_scalar.h>
#include <aclnnop/aclnn_gt_scalar.h>
#include <aclnnop/aclnn_ge_scalar.h>
#include <aclnnop/aclnn_eq_scalar.h>
#include <aclnnop/aclnn_ne_scalar.h>

namespace jittor
{
    // ACL reads the alpha scalar as raw bytes in the tensor's dtype, so the
    // float16 unit scalar needs a two-byte host value. `__fp16` is an ARM-only
    // compiler extension and `_Float16` does not exist on x86-64 before
    // GCC 12, so an x86-64 host build cannot name a 16-bit float type. Carry
    // the IEEE binary16 encoding instead; 0x3c00 is 1.0.
    struct Float16Unit
    {
        uint16_t bits;

        explicit Float16Unit(int value) : bits(0x3c00)
        {
            ASSERT(value == 1) << "Float16Unit only encodes the unit scalar";
        }
    };

    template <typename T, aclDataType DType>
    struct UnitScalarHolder
    {
        T value = static_cast<T>(1);
        aclScalar *scalar = aclCreateScalar(&value, DType);

        ~UnitScalarHolder()
        {
            aclDestroyScalar(scalar);
        }
    };

    template <typename T, aclDataType DType>
    static aclScalar *getUnitScalar()
    {
        // aclnn launches asynchronously and may still read the scalar after
        // the execute launcher returns. Cache one immutable scalar per dtype so its
        // lifetime covers every queued Add/Sub invocation.
        static UnitScalarHolder<T, DType> holder;
        return holder.scalar;
    }

    BinaryOpRunner::BinaryOpRunner() : BaseOpRunner("binary")
    {
        use_nchw = false;
        is_group_op = true;
    }

    void BinaryOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        aclScalar *alpha = nullptr;

        if (name == "Add" || name == "Sub")
        {
            if (get_dtype(in_[0]->dtype()) == ACL_FLOAT)
            {
                alpha = getUnitScalar<float, ACL_FLOAT>();
            }
            else if (get_dtype(in_[0]->dtype()) == ACL_FLOAT16)
            {
                alpha = getUnitScalar<Float16Unit, ACL_FLOAT16>();
            }
            else if (get_dtype(in_[0]->dtype()) == ACL_BF16)
            {
                alpha = getUnitScalar<float, ACL_FLOAT>();
            }
            else if (get_dtype(in_[0]->dtype()) == ACL_INT64)
            {
                alpha = getUnitScalar<int64_t, ACL_INT64>();
            }
            else if (get_dtype(in_[0]->dtype()) == ACL_INT32)
            {
                alpha = getUnitScalar<int, ACL_INT32>();
            }
            else if (get_dtype(in_[0]->dtype()) == ACL_INT8)
            {
                alpha = getUnitScalar<int8_t, ACL_INT8>();
            }
            else if (get_dtype(in_[0]->dtype()) == ACL_INT16)
            {
                alpha = getUnitScalar<int16_t, ACL_INT16>();
            }
            else if (get_dtype(in_[0]->dtype()) == ACL_UINT8)
            {
                alpha = getUnitScalar<uint8_t, ACL_UINT8>();
            }
            else if (get_dtype(in_[0]->dtype()) == ACL_UINT16)
            {
                alpha = getUnitScalar<uint16_t, ACL_UINT16>();
            }
            else if (get_dtype(in_[0]->dtype()) == ACL_UINT32)
            {
                alpha = getUnitScalar<uint32_t, ACL_UINT32>();
            }
            else if (get_dtype(in_[0]->dtype()) == ACL_BOOL)
            {
                alpha = getUnitScalar<bool, ACL_BOOL>();
            }
            else
            {
                LOGf << "Not supported dtype: " << in_[0]->dtype();
            }

            if (!alpha) LOGf << name << ": failed to create binary scalar alpha";
        }
        if (scalar_left && scalar_op == ns_divide)
        {
            ret = aclnnReciprocalGetWorkspaceSize(inputTensors[0], outputTensors[0], &workspaceSize, &executor);
            launch(ret, aclnnReciprocal, true);
            return;
        }
        if (scalar)
        {
            auto *x = inputTensors[0];
            auto *out = outputTensors[0];
            auto run = [&](auto query, auto execute, auto... arguments) {
                auto status = query(x, scalar, arguments..., out, &workspaceSize, &executor);
                launch(status, execute, true);
            };
            if (scalar_op == ns_add) run(aclnnAddsGetWorkspaceSize, aclnnAdds, alpha);
            else if (scalar_op == ns_subtract && scalar_left) run(aclnnRsubsGetWorkspaceSize, aclnnRsubs, alpha);
            else if (scalar_op == ns_subtract) run(aclnnSubsGetWorkspaceSize, aclnnSubs, alpha);
            else if (scalar_op == ns_multiply) run(aclnnMulsGetWorkspaceSize, aclnnMuls);
            else if (scalar_op == ns_divide) run(aclnnDivsGetWorkspaceSize, aclnnDivs);
            else if (scalar_op == ns_less) run(aclnnLtScalarGetWorkspaceSize, aclnnLtScalar);
            else if (scalar_op == ns_less_equal) run(aclnnLeScalarGetWorkspaceSize, aclnnLeScalar);
            else if (scalar_op == ns_greater) run(aclnnGtScalarGetWorkspaceSize, aclnnGtScalar);
            else if (scalar_op == ns_greater_equal) run(aclnnGeScalarGetWorkspaceSize, aclnnGeScalar);
            else if (scalar_op == ns_equal) run(aclnnEqScalarGetWorkspaceSize, aclnnEqScalar);
            else if (scalar_op == ns_not_equal) run(aclnnNeScalarGetWorkspaceSize, aclnnNeScalar);
            else LOGf << "Invalid ACL scalar operator" << scalar_op;
            return;
        }
        AclWorkspaceArguments args;
        args.x = inputTensors[0];
        args.y = inputTensors[1];
        args.output = outputTensors[0];
        args.alpha = alpha;
        ret = it->second.workspace(args, &workspaceSize, &executor);
        launch(ret, it->second.launcher(), true);

        return;
    }
}
